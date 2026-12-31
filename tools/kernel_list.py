"""kernel_list.py - kernels.json, the list of kernels people can install: reads and checks it, and writes a release's entry
from the kernel's archives. docs/kernels.md says what is in it.

usage: python tools/kernel_list.py [--list <file>] check [--online]
       python tools/kernel_list.py [--list <file>] add <archive>... [--repository <address>] [--url <folder's address>]
  check           whether the list keeps to its form; --online downloads every archive and compares size and checksum
  add             the archives of one release of one kernel (tools/package.py --kernel), one for each platform
  --repository    where the kernel's sources are: needed for a kernel that is not on the list yet
  --url           where the archives can be downloaded; the release v<version> of the repository when it is not given
"""
import argparse, hashlib, io, json, pathlib, re, sys, tarfile, urllib.request, zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLATFORMS = ("win-arm64", "win-x64", "linux-arm64", "linux-x64")
PLAIN = re.compile(r"(?!\.+$)[A-Za-z0-9._-]+")
VERSION = re.compile(r"\d+\.\d+\.\d+")
ADDRESS = re.compile(r"https://\S+|http://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?/\S*")
GPU = re.compile(r"[a-z]+:[a-z0-9.]+")   # <maker>:<architecture>, as "nvidia:12.1" and "amd:gfx1151"
MODEL = ("title", "about", "license", "platforms", "memory", "options", "parts")


def gpu_problem(model):
    """What is wrong with the graphics cards a model.json names; empty: nothing. One that names none runs on every computer."""
    for gpus in (model.get("gpus", []), *(p.get("gpus", []) for p in model.get("parts", []))):
        if not isinstance(gpus, list):
            return "gpus is no list"
        for gpu in gpus:
            if not isinstance(gpu, str) or not GPU.fullmatch(gpu):
                return f"'{gpu}' is no graphics card written as <maker>:<architecture>"
    if unknown := [gpu for gpu in model.get("memory_on", {}) if gpu not in model.get("gpus", [])]:
        return f"memory_on names {', '.join(unknown)}, which gpus does not"
    return ""


def problems(value):
    """What is wrong with a list, one sentence each."""
    if not isinstance(value, dict) or value.get("format") != 1 or not isinstance(value.get("kernels"), list):
        return ["it is not a list of kernels in format 1"]
    out, names = [], []
    for k in value["kernels"]:
        name = k.get("name", "")
        names.append(name)
        if not PLAIN.fullmatch(name):
            out.append(f"'{name}' is no plain name")
        if not ADDRESS.fullmatch(k.get("repository", "")):
            out.append(f"{name}: its repository has no address")
        if not k.get("releases"):
            out.append(f"{name}: there is no release")
        versions = []
        for r in k.get("releases", []):
            at = f"{name} {r.get('version')}"
            made_for = r.get("interface") if isinstance(r.get("interface"), int) else 0
            versions.append((made_for, numbers(r.get("version", ""))))
            if not VERSION.fullmatch(r.get("version", "")) or made_for <= 0:
                out.append(f"{at}: version or interface is none")
            if not re.fullmatch("[0-9a-f]{40}", r.get("commit", "")):
                out.append(f"{at}: the commit is not a whole one")
            model = r.get("model", {})
            if model.get("format") != 1 or model.get("kernel") != name or any(key not in model for key in MODEL):
                out.append(f"{at}: model is not this kernel's model.json")
            elif wrong := gpu_problem(model):
                out.append(f"{at}: {wrong}")
            if not r.get("packages"):
                out.append(f"{at}: there is no package")
            for platform, p in r.get("packages", {}).items():
                if platform not in PLATFORMS or platform not in model.get("platforms", []):
                    out.append(f"{at}: {platform} is no platform of its model.json")
                if not ADDRESS.fullmatch(p.get("url", "")):
                    out.append(f"{at}, {platform}: '{p.get('url')}' is no address to download from")
                if not isinstance(p.get("size"), int) or p["size"] <= 0 or not re.fullmatch("[0-9a-f]{64}", p.get("sha256", "")):
                    out.append(f"{at}, {platform}: size or checksum is none")
        if versions != sorted(versions, reverse=True) or len({i for i, _ in versions}) != len(versions):
            out.append(f"{name}: the releases are not one for each interface, the newest first")
    if len(set(names)) != len(names):
        out.append("a kernel is there twice")
    if value.get("default") not in names:
        out.append(f"the default kernel, {value.get('default')}, is not on the list")
    return out


def numbers(version):
    return [int(n) for n in re.findall(r"\d+", version)]


def die(text):
    print("kernel_list.py: " + text, file=sys.stderr)
    sys.exit(1)


def read(path):
    """The list in a file; ends the program when it is none."""
    try:
        value = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        die(f"{path} cannot be read: {e}")
    if wrong := problems(value):
        die(f"{path}: " + "; ".join(wrong))
    return value


def from_archive(path):
    """package.json and model.json of a kernel's archive."""
    data, texts = path.read_bytes(), {}
    if path.name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            texts = {n: z.read(n) for n in names if n.count("/") == 1 and n.endswith(".json")}
    else:
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            names = [m.name for m in t if m.isfile()]
            texts = {n: t.extractfile(n).read() for n in names if n.count("/") == 1 and n.endswith(".json")}
    folder = names[0].split("/")[0]
    try:
        package, model = (json.loads(texts[f"{folder}/{n}"]) for n in ("package.json", "model.json"))
    except (KeyError, ValueError):
        die(f"{path} is not the archive of a kernel: package.json or model.json is missing in it")
    if package.get("name") != "nibbler-kernel" or package.get("kernel") != folder or model.get("kernel") != folder:
        die(f"{path} is not the archive of a kernel, or not of the one it is named after")
    return package, model, {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def add(path, archives, repository, url):
    value = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"format": 1, "default": "", "kernels": []}
    seen, packages = None, {}
    for archive in sorted(archives):
        package, model, file = from_archive(archive)
        release = {**{k: package[k] for k in ("version", "interface", "commit")}, "model": model}
        if seen and seen != (package["kernel"], release):
            die(f"{archive.name} is not from the same release as the others: kernel, version, interface, commit or model.json differ")
        seen = package["kernel"], release
        packages[package["platform"]] = {"name": archive.name, **file}
    name, release = seen
    entry = next((k for k in value["kernels"] if k["name"] == name), None)
    if not entry:
        if not repository:
            die(f"{name} is not on the list yet: --repository says where its sources are")
        entry = {"name": name, "repository": "", "releases": []}
        value["kernels"].append(entry)
    entry["repository"] = (repository or entry["repository"]).rstrip("/").removesuffix(".git")
    base = (url or f"{entry['repository']}/releases/download/v{release['version']}").rstrip("/")
    release["packages"] = {p: {"url": f"{base}/{packages[p]['name']}", **{k: packages[p][k] for k in ("size", "sha256")}}
                           for p in PLATFORMS if p in packages}
    entry["releases"] = sorted([release] + [r for r in entry["releases"] if r["interface"] != release["interface"]],
                               key=lambda r: r["interface"], reverse=True)
    value["default"] = value["default"] or name
    if wrong := problems(value):
        die("; ".join(wrong))
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{path.name}: {name} {release['version']} for {', '.join(release['packages'])}; graphics cards: {', '.join(release['model'].get('gpus', [])) or 'none needed'}")
    if missing := [p for p in release["model"]["platforms"] if p not in packages]:
        print(f"  note: its model.json names {', '.join(missing)} too, and there is no archive for that")


def check_online(value):
    bad = 0
    for k in value["kernels"]:
        for r in k["releases"]:
            for platform, p in r["packages"].items():
                try:
                    with urllib.request.urlopen(p["url"], timeout=60) as answer:
                        data = answer.read(p["size"] + 1)
                    right = len(data) == p["size"] and hashlib.sha256(data).hexdigest() == p["sha256"]
                    said = "right" if right else "ANOTHER FILE than the list says"
                except OSError as e:
                    right, said = False, f"NOT THERE: {e}"
                bad += not right
                print(f"{k['name']} {r['version']} {platform}: {said}")
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", type=pathlib.Path, default=ROOT / "kernels.json")
    what = p.add_subparsers(dest="what", required=True)
    c = what.add_parser("check")
    c.add_argument("--online", action="store_true")
    c = what.add_parser("add")
    c.add_argument("archives", type=pathlib.Path, nargs="+")
    c.add_argument("--repository", default="")
    c.add_argument("--url", default="")
    a = p.parse_args()
    if a.what == "add":
        archives = [f for x in a.archives for f in (x.parent.glob(x.name) if "*" in x.name else [x])]   # cmd.exe leaves the * to the program
        return add(a.list, [f for f in archives if f.suffix != ".sha256"], a.repository, a.url)
    value = read(a.list)
    print(f"{a.list.name}: {len(value['kernels'])} kernels, " + ", ".join(f"{k['name']} {k['releases'][0]['version']}" for k in value["kernels"]))
    if a.online and check_online(value):
        sys.exit(1)


if __name__ == "__main__":
    main()
