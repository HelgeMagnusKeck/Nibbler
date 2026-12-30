"""common.py - what the Python side of install.sh and uninstall.sh shares: messages, questions, JSON files, and which model
files in an installation came from the installer.
"""
import hashlib, json, os, pathlib, re, sys

# What may become the name of a file or a folder. Names in a model.json and in the list of kernels come from elsewhere.
PLAIN = re.compile(r"(?!\.+$)[A-Za-z0-9._-]+")
YELLOW, OFF = ("\033[33m", "\033[0m") if sys.stdout.isatty() else ("", "")


class Problem(Exception):
    """A sentence for the user; nothing was changed."""


def say(text=""):
    print(text, flush=True)


def warn(text):
    say(f"{YELLOW}Note: {text}{OFF}")


def read_json(path):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise Problem(f"{path} cannot be read as JSON: {e}")


def nice(value, indent=""):
    """Objects over several lines, lists of plain values in one."""
    inner = indent + "  "
    if isinstance(value, dict) and value:
        return "{\n" + ",\n".join(f"{inner}{json.dumps(k, ensure_ascii=False)}: {nice(v, inner)}" for k, v in value.items()) + f"\n{indent}}}"
    if isinstance(value, list) and any(isinstance(v, dict) for v in value):
        return "[\n" + ",\n".join(inner + nice(v, inner) for v in value) + f"\n{indent}]"
    return json.dumps(value, ensure_ascii=False)


def write_json(path, value, mode=0o644):
    """Written beside its place first, so that a computer that goes off leaves the old file or the new one."""
    new = pathlib.Path(f"{path}.new")
    new.unlink(missing_ok=True)
    with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "w", encoding="utf-8") as f:
        f.write(nice(value) + "\n")
    new.replace(path)


def size_text(n):
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


def inside(path, folder):
    return pathlib.Path(folder) in pathlib.Path(path).parents


def answer(question):
    print(question + " ", end="", flush=True)
    line = sys.stdin.readline()
    if not line:
        raise Problem("There was no answer.")
    return line.strip()


def yes(question, default):
    a = answer(f"{question} {'[Y/n]' if default else '[y/N]'}")
    return a.lower().startswith("y") if a else default


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def own_file(root, name):
    """A model file in the installation's own models folder and what an unfinished download left of it, where they are
    there. A link to a folder elsewhere is the user's, and not followed."""
    models = (pathlib.Path(root) / "models").resolve()
    path = models / name
    if all(PLAIN.fullmatch(word) for word in name.split("/")) and path.parent.resolve() == path.parent:
        yield from (f for f in (path, path.with_name(path.name + ".part")) if f.is_file())


def model_files(root, kernels):
    """The model files of some kernels in the installation's own models folder: those their model.json names"""
    for kernel in kernels:
        file = pathlib.Path(root) / "bin" / "kernels" / kernel / "model.json"
        if not file.is_file():
            continue
        try:
            names = [f"{p['folder']}/{f['name']}" for p in read_json(file)["parts"] for f in p["files"]]
        except (Problem, KeyError, TypeError) as e:
            warn(f"{file} cannot be used: {e}")
            continue
        for name in names:
            yield from own_file(root, name)


def folders_in(path):
    """The names of the folders in a folder, which need not be there"""
    return sorted(p.name for p in path.iterdir() if p.is_dir()) if path.is_dir() else []
