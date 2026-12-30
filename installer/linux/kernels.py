"""kernels.py - the installer's part about kernels: the list of those that can be had, their archives, and the kernels of an
installation. docs/kernels.md in the server's repository says how all this is meant. The list and the archives come from
elsewhere: names, addresses and checksums in them are looked at before they are used.

A kernel here is a dictionary: name, version, folder, described (its options as the server tells them; missing: it does
not fit the server, or is not here), unfit (why it does not fit), model (its model.json), offer (its entry on the list),
size (its archive's), why (there is no model).
"""
import json, os, pathlib, re, shutil, subprocess, tarfile, tempfile, zipfile, zlib

from common import PLAIN, Problem, read_json, say, sha256, size_text, warn
from gpus import NVIDIA_DRIVER, old_driver, words

LIST = "https://raw.githubusercontent.com/HelgeMagnusKeck/Nibbler/main/kernels.json"
# Where something may be downloaded from; the second form is this computer, for tests
ADDRESS = re.compile(r'https://[^\s"]+|http://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?/[^\s"]*')
SHA256 = re.compile("[0-9a-f]{64}")
# package.json is copied last: it says which version the others are
FILES = ("kernel.so", "model.json", "NOTICES.md", "LICENSE", "package.json")


def numbers(version):
    return tuple(map(int, version.split("."))) if re.fullmatch(r"\d{1,9}\.\d{1,9}\.\d{1,9}", str(version)) else (0, 0, 0)


def download(url, to, limit, *patience):
    """A file whole. patience: curl's options for how long it may take."""
    r = subprocess.run(["curl", "-sS", "-gfL", "--proto", "=http,https", "--proto-redir", "=https", "--connect-timeout", "10",
                        "--max-filesize", str(limit), *patience, "-o", str(to), url], stderr=subprocess.PIPE, text=True, errors="replace")
    if r.returncode:
        raise Problem(f"{(r.stderr.strip().splitlines() or [''])[-1]} (curl's exit code {r.returncode})")


def unpack(archive, to):
    def look(names):
        if any(name.startswith(("/", "\\")) or ".." in re.split(r"[\\/]", name) or ":" in name for name in names):
            raise Problem(f"{archive} has names in it that lead out of its folder. It is not unpacked.")
    try:
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                look(z.namelist())
                z.extractall(to)
        else:
            with tarfile.open(archive) as t:
                look(t.getnames())
                t.extractall(to, filter="data")
    except (OSError, ValueError, EOFError, zlib.error, zipfile.BadZipFile, tarfile.TarError) as e:
        raise Problem(f"{archive} cannot be unpacked: {e}")


class Kernels:
    """The kernels that are here (all, by name) and the list. request: what install.sh knows (models.py)"""

    def __init__(self, request):
        self.source, self.platform, self.force = pathlib.Path(request["source"]), request["platform"], request["force"]
        self.exe, self.temp = self.source / "bin" / "nibbler", pathlib.Path(request["temp"])
        self.gpus = request["gpus"]
        self.interface = read_json(self.source / "package.json").get("interface")
        self.list = None
        self.all = self.installed(self.source / "bin" / "kernels")

    # ---- What a model.json says

    def limit(self, m, kernel, where):
        """A model.json with only the parts for this platform and card. Its names become paths, so they must be plain names."""
        if m.get("format") != 1:
            raise Problem(f"{where} has format {m.get('format')}, which this installer does not know.")
        if m.get("kernel") != kernel:
            raise Problem(f"{where} is about the kernel '{m.get('kernel')}', not {kernel}.")
        for key in ("title", "about", "license", "parts"):
            if not m.get(key):
                raise Problem(f"{where} has no {key}.")
        parts, its = [], self.gpu_of(m)
        cards = {g["id"] for g in ([its] if its else [] if self.unsure_of(m) else self.gpus)}
        for p in m["parts"]:
            for key in ("name", "title", "about", "folder", "required", "option", "files"):
                if key not in p:
                    raise Problem(f"{where} has a part without '{key}'.")
            for name in (p["folder"], *([p["file"]] if p.get("file") else []), *(n for f in p["files"] for n in f["name"].split("/"))):
                if not PLAIN.fullmatch(name):
                    raise Problem(f"{where} names '{name}', which is no plain name.")
            for f in p["files"]:
                if not SHA256.fullmatch(f.get("sha256", "")):
                    raise Problem(f"{where} has no checksum for {f['name']}.")
            if self.platform in p.get("platforms", [self.platform]) and (not cards or not p.get("gpus") or cards & set(p["gpus"])):
                parts.append(p)
        return {**m, "options": m.get("options", {}), "parts": parts}

    def gpu_of(self, m):
        """The graphics card a model runs on here: the first of this computer's that it names. None: it names none of them"""
        return next((g for g in self.gpus if g["id"] in (m.get("gpus") or [])), None)

    def unsure_of(self, m):
        """The graphics card a model may run on: none is one that it names, and of this one, by a maker it names, the architecture
        is not known"""
        makers = [gpu.partition(":")[0] + ":" for gpu in m.get("gpus") or []]
        return None if self.gpu_of(m) else next((g for g in self.gpus if g["id"] in makers), None)

    def obstacle(self, m):
        """Why a model is not for this computer; empty: it is, or nobody knows. Without a card, or with --force, the card does not
        count."""
        if self.platform not in m.get("platforms", [self.platform]):
            return f"it is not made for {self.platform}"
        if m.get("gpus") and self.gpus and not self.force and not self.gpu_of(m) and not self.unsure_of(m):
            return (f"it needs a graphics card of this kind: {' or '.join(map(words, m['gpus']))}; "
                    f"this computer has: {' and '.join(words(g['id'], g['name']) for g in self.gpus)}")
        if (gpu := self.gpu_of(m)) and old_driver(gpu) and not self.force:
            return f"it needs NVIDIA's driver {NVIDIA_DRIVER} or newer, and this computer has {gpu['driver']}"
        return ""

    # ---- The list

    def entry(self, k):
        """An entry of the list with its release for this server and platform. A release for others is not looked at closely:
        it may have a form that only their installers know."""
        name = k.get("name")
        if not isinstance(name, str) or not PLAIN.fullmatch(name):
            raise Problem("its name is no plain name")
        releases = k.get("releases")
        if not releases:
            raise Problem("it has no release")
        e = {"name": name, "title": str(releases[0].get("model", {}).get("title") or name), "version": "", "model": None, "why": "",
             "sums": [p.get("sha256") for r in releases for p in r.get("packages", {}).values()]}
        ours = [r for r in releases if r.get("interface") == self.interface]
        r = next((r for r in ours if r.get("packages", {}).get(self.platform)), None)
        if not r:
            newer = [r for r in releases if r.get("interface", 0) > (self.interface or 0) and r.get("packages", {}).get(self.platform)]
            e["why"] = (f"there is no version of its kernel for {self.platform}" if ours else "its kernel needs a newer version of the server" if newer
                        else "there is no version of its kernel for this version of the server")
            return e
        e["package"] = p = r["packages"][self.platform]
        e["version"] = r.get("version")
        if not re.fullmatch(r"\d+\.\d+\.\d+", str(e["version"])):
            raise Problem(f"'{e['version']}' is no version")
        if not ADDRESS.fullmatch(p.get("url", "")):
            raise Problem(f"'{p.get('url')}' is no address to download from")
        if not SHA256.fullmatch(p.get("sha256", "")) or not isinstance(p.get("size"), int) or p["size"] <= 0:
            raise Problem("its archive has no size or no checksum")
        e["model"] = self.limit(r.get("model", {}), name, "its model.json")
        return e

    def read_list(self, where):
        file = where
        if re.match("https?://", where):
            if not ADDRESS.fullmatch(where):
                raise Problem("it is no address to download from (https://)")
            file = self.temp / "kernels.json"
            download(where, file, 16 << 20, "--max-time", "20")
        value = read_json(file)
        if not isinstance(value, dict) or value.get("format") != 1 or not isinstance(value.get("kernels"), list):
            raise Problem("it is not a list of kernels in format 1")
        entries = {}
        for k in value["kernels"]:
            try:
                e = self.entry(k)
                if e["name"] in entries:
                    raise Problem("it is there twice")
                entries[e["name"]] = e
            except (Problem, AttributeError, KeyError, TypeError) as e:
                name = k.get("name") if isinstance(k, dict) else k
                warn(f"The entry '{name}' of the list of kernels is left out: {str(e).rstrip('.')}.")
        return entries

    def listed(self):
        """The list, read when something first needs it: the current one, or without a connection the copy that came with the
        server. NIBBLER_KERNEL_LIST names another one, and then only that one counts."""
        if self.list is None:
            other = os.environ.get("NIBBLER_KERNEL_LIST")
            try:
                self.list = self.read_list(other or LIST)
            except Problem as e:
                why = str(e).rstrip(".")
                if other:
                    raise Problem(f"The list of kernels {other} (NIBBLER_KERNEL_LIST) cannot be used: {why}.")
                warn(f"The current list of kernels cannot be had ({why}). The copy that came with the server is used.")
                self.list = self.read_list(str(self.source / "kernels.json"))
        return self.list

    # ---- Looking at kernels

    def describe(self, folder):
        """The kernels in a folder with their options as the server itself reads them, and its sentences about the others"""
        r = subprocess.run([str(self.exe), "--kernels", str(folder), "--describe"], capture_output=True, encoding="utf-8", errors="replace")
        if r.returncode:
            raise Problem(f"{self.exe} does not run on this computer (exit code {r.returncode}): {r.stderr.strip()}")
        return json.loads(r.stdout)["kernels"], [re.sub("^(warning|error): ", "", line) for line in r.stderr.splitlines() if line]

    def other_interface(self, info):
        made_for = info.get("interface")
        if made_for and made_for != self.interface:
            return f"it is made for version {made_for} of the kernel interface, and this server has version {self.interface}"
        return ""

    def model_of(self, folder, name):
        file = folder / "model.json"
        return self.limit(read_json(file), name, file) if file.is_file() else self.no_model(name)

    @staticmethod
    def no_model(name):
        """What stands in for the model.json of a kernel without one"""
        return {"kernel": name, "title": name, "options": {}, "parts": []}

    def installed(self, folder):
        """The kernels of an installation or a package by name, also those that do not fit this server"""
        found = {}
        described, said = self.describe(folder)
        described = {k["name"]: k for k in described}
        for at in sorted(folder.iterdir()) if folder.is_dir() else []:
            if not (at / "kernel.so").is_file():
                continue
            try:
                info = read_json(at / "package.json") if (at / "package.json").is_file() else {}
            except Problem as e:
                info = warn(e) or {}
            why = self.other_interface(info) or next((s for s in said if f"/{at.name}/kernel.so " in s), "")
            if not why and at.name not in described:
                continue   # a folder with another name than its kernel's: the user's own doing
            k = {"name": at.name, "version": described[at.name]["version"] if at.name in described else info.get("version", ""), "folder": str(at)}
            if why:
                k.update(unfit=why.replace(f"{at}/", ""), why="its kernel does not fit this version of the server", model=None)
            else:
                k["described"] = described[at.name]
                try:
                    k["model"] = self.model_of(at, at.name)
                except Problem as e:
                    warn(f"{e} The kernel is taken for one without a model.json.")
                    k["model"] = self.no_model(at.name)
            found[at.name] = k
        return found

    def look_at(self, where):
        """A kernel in a folder or an archive: puts its files into a folder of their own and lets the server load it there,
        alone. Fails when it is none for this server."""
        place = pathlib.Path(tempfile.mkdtemp(dir=self.temp))
        folder = where = pathlib.Path(where)
        if where.is_file():
            folder = place / "unpacked"
            unpack(where, folder)
        found = [p for p in folder.rglob("kernel.so") if p.is_file() and not p.is_symlink()]
        if len(found) != 1:
            raise Problem(f"{where} has {len(found)} files named kernel.so, not one: a kernel for this system is one such file.")
        alone = place / "kernels" / "kernel"
        alone.mkdir(parents=True)
        for f in FILES:
            if (found[0].parent / f).is_file():
                shutil.copyfile(found[0].parent / f, alone / f)
        info = alone / "package.json"
        why = self.other_interface(read_json(info)) if info.is_file() else ""
        if not why:
            described, said = self.describe(alone.parent)
            if not described:
                why = " ".join(said).replace(f"{alone}/", "")
        if why:
            raise Problem(f"The server cannot use the kernel in {where}: {why}.")
        name = described[0]["name"]
        if not PLAIN.fullmatch(name):
            raise Problem(f"The kernel calls itself '{name}', which cannot be the name of a folder.")
        return {"name": name, "version": described[0]["version"], "folder": str(alone), "described": described[0], "model": self.model_of(alone, name)}

    def fetch(self, offer):
        """Downloads a kernel of the list and looks at it. Fails, and has changed nothing, when it is not what the list says."""
        title, package = f"{offer['name']} {offer['version']}", offer["package"]
        say(f"  downloading the kernel {title} ({size_text(package['size'])})")
        file = self.temp / f"{offer['name']}.archive"
        try:
            download(package["url"], file, package["size"], "--retry", "2", "--speed-limit", "1024", "--speed-time", "30")
        except Problem as e:
            raise Problem(f"The kernel {title} could not be downloaded from {package['url']}: {str(e).rstrip('.')}.")
        if file.stat().st_size != package["size"] or sha256(file) != package["sha256"]:
            raise Problem(f"The kernel {title} arrived damaged, or is another file than the one on the list: its checksum is not right.")
        k = self.look_at(file)
        if (k["name"], k["version"]) != (offer["name"], offer["version"]):
            raise Problem(f"The archive of the kernel {title} has another one in it: {k['name']} {k['version']}.")
        return {**k, "offer": offer, "size": package["size"]}

    # ---- Choosing kernels

    def usable(self, name):
        return "described" in self.all.get(name, {})

    def add_offers(self):
        """Puts the entries of the list beside the kernels that are here, which stay as they are when they can be used"""
        for name, o in self.listed().items():
            if self.usable(name):
                continue
            k = self.all.setdefault(name, {"name": name})
            k.update(offer=o, why=o["why"])
            if k.get("version") and not o["why"] and numbers(o["version"]) < numbers(k["version"]):
                k["why"] = f"the list has only {o['version']} of its kernel, and {k['version']} is installed"
            k["model"] = None if k["why"] else o["model"]

    def update(self, replace):
        """Kernels that are here and have a newer version on the list, or do not fit and have one that does: replace gets the new
        kernel and the one it replaces. One that cannot be had stays as it is; returned are the names of these."""
        missed = []
        for k in list(self.all.values()):
            o = self.listed().get(k["name"])
            if not o or not o["model"]:
                continue
            new, old = numbers(o["version"]), numbers(k["version"])
            if new < old or (new == old and "described" in k):
                continue
            try:
                if why := self.obstacle(o["model"]):
                    raise Problem(f"The kernel {k['name']} {o['version']} is not for this computer: {why}.")
                replace(self.fetch(o), k)
            except Problem as e:
                warn(f"{e} The kernel {k['name']} {k['version']} stays as it is.")
                missed.append(k["name"])
        return missed


def install(kernel, root):
    """Copies a kernel into the installation. A file the new version does not have goes."""
    to = pathlib.Path(root) / "bin" / "kernels" / kernel["name"]
    to.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        source = pathlib.Path(kernel["folder"]) / f
        if source.is_file():
            new = to / (f + ".new")   # a new file, since one that is loaded cannot be written into
            shutil.copyfile(source, new)
            new.replace(to / f)
        else:
            (to / f).unlink(missing_ok=True)
