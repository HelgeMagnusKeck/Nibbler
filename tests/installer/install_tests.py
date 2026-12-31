"""install_tests.py - the package and the installer as a user meets them: tools/package.py packs this build, and the
installer of this system runs from the unpacked archive. A web server in this process stands in for Hugging Face and for
the places where the list of kernels and their archives lie, the full example kernel and kernel.cpp's stand-ins for the
real ones. Everything happens in a folder of its own, and no address outside this computer is asked for anything.

usage: python tests/installer/install_tests.py <folder with the programs> [<group>...]
"""
import copy, hashlib, http.client, http.server, io, json, os, pathlib, random, re, shutil, subprocess, sys, tarfile
import tempfile, threading, time, traceback, zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BIN = pathlib.Path(sys.argv[1]).resolve()
ROOT = pathlib.Path(__file__).resolve().parents[2]
WINDOWS = os.name == "nt"
EXE, LIBRARY = ("nibbler.exe", "kernel.dll") if WINDOWS else ("nibbler", "kernel.so")
TEMP = pathlib.Path(tempfile.mkdtemp(prefix="nibbler-install-"))
REPO, COMMIT = "somebody/model", "0" * 40
rng = random.Random(1)


# ---- What the tests count and print -----------------------------------------------------------------------------------

class Group(threading.local):
    lines, failed, place = None, 0, None


group = Group()


def check(ok, what, got=None):
    group.lines.append(("ok      " if ok else "FAILED  ") + what + ("" if ok or got is None else f"\n        got: {str(got)[-2500:]}"))
    group.failed += not ok


# ---- The web server ---------------------------------------------------------------------------------------------------

class Hub(http.server.BaseHTTPRequestHandler):
    """The first folder of an address names the installation that asks. files: the content of the rest of the address, or of
    the whole one; faults: what goes wrong with it the next times"""
    files, faults, log = {}, {}, []

    def log_message(self, *_):
        pass

    def do_GET(self):
        _, place, path = self.path.split("/", 2)
        path, asked = "/" + path, self.headers.get("Range")
        self.log.append((place, path.rsplit("/", 1)[1], asked))
        data, faults = self.files.get(self.path, self.files.get(path)), self.faults.get(self.path, self.faults.get(path, []))
        fault = faults.pop(0) if faults else None
        if data is None:
            return self.send_error(404)
        start = int(re.match(r"bytes=(\d+)-", asked)[1]) if asked and fault != "whole" else 0
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        body = data[start:]
        if fault == "garble":
            body = bytes(b ^ 1 for b in body)
        self.wfile.write(body[:len(body) // 2] if fault == "cut" else body)
        if fault == "cut":
            self.close_connection = True

    def do_CONNECT(self):   # as the proxy for https: who wants to leave this computer is turned away
        self.log.append(("connect", self.path, None))
        self.send_error(403)


def model_file(kernel, folder, files, option="", **more):
    """A part of a model.json whose files the web server has"""
    entries = []
    for name, data in files.items():
        path = f"{kernel}/{folder}/{name}"
        Hub.files[f"/{REPO}/resolve/{COMMIT}/{path}"] = data
        entries.append({"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "repo": REPO, "commit": COMMIT, "path": path})
    return {"name": more.pop("name"), "title": folder, "about": "It helps.", "folder": folder, "required": True, "option": option, "file": "",
            "files": entries, **more}


def model_json(kernel, options, *parts):
    return {"format": 1, "kernel": kernel, "title": f"Model of {kernel}", "about": "A model.", "license": {"name": "L 1", "url": "https://l.example"},
            "gpus": ["nvidia:12.1"], "platforms": ["win-arm64", "win-x64", "linux-arm64", "linux-x64"],
            "memory": {"gpu_gib": 1, "ram_gib": 1}, "options": options, "parts": list(parts)}


def config(name, context=16384):
    return json.dumps({"model_type": name, "max_context": context}).encode()


MODELS = {
    "fake-full": model_json("fake-full", {"slots": 2},
        model_file("fake-full", "full", {"config.json": config("nibbler-fake-full"), "data.bin": rng.randbytes(400_000)}, name="model"),
        model_file("fake-full", "words", {"system.txt": b"Be brief."}, "systemFile", name="words", required=False, recommended=True,
                   file="system.txt", **{"with": {"effort": "low"}, "without": {"shout": True}})),
    "qwen4": model_json("qwen4", {"context": 196608},
        model_file("qwen4", "qwen4-nvfp4", {"config.json": config("qwen4"), "a.bin": rng.randbytes(1000)}, name="model"),
        model_file("qwen4", "dflash2", {"config.json": b"{}", "d.bin": rng.randbytes(500)}, "drafter", name="drafter"),
        model_file("qwen4", "w4", {"dense.bin": rng.randbytes(300)}, "w4File", name="w4", required=False, recommended=True, file="dense.bin",
                   without={"w4": False})),
    "nano5": model_json("nano5", {"context": 262144, "slots": 8, "trunk8": True, "headScreen": 16384, "copyWide": "128"},
        model_file("nano5", "mistral-5-nano", {"config.json": config("nano5"), "b.bin": rng.randbytes(1000)}, name="model"),
        model_file("nano5", "trunk4", {"trunk.bin": rng.randbytes(300)}, "trunk4File", name="trunk4", required=False, file="trunk.bin",
                   **{"with": {"trunk4": "all"}})),
    "cascade3": model_json("cascade3", {},
        model_file("cascade3", "cascade-3", {"config.json": config("cascade3"), "c.bin": rng.randbytes(1000)}, name="model"),
        model_file("cascade3", "cascade-3-dflash2", {"e.bin": rng.randbytes(300)}, "drafter", name="drafter", required=False)),
}


def put_part(folder, kernel, index=0):
    """The files of a part of a model, as somebody has them already"""
    folder.mkdir(parents=True, exist_ok=True)
    for f in MODELS[kernel]["parts"][index]["files"]:
        (folder / f["name"]).write_bytes(Hub.files[f"/{REPO}/resolve/{COMMIT}/{f['path']}"])
    return folder


def listing(folder):
    return {p.relative_to(folder).as_posix(): (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.rglob("*") if p.is_file()}


# ---- The package and its scripts --------------------------------------------------------------------------------------

def tool(name, *args):
    r = subprocess.run([sys.executable, "-IB", ROOT / "tools" / name, *map(str, args)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"FAILED  {name} {' '.join(map(str, args))}: {r.stdout}{r.stderr}")


def make_build(name, kernels):
    """A folder like a build's with some kernels in it: {folder: where its file is}"""
    make = TEMP / name
    (make / "kernels").mkdir(parents=True)
    shutil.copy2(BIN / EXE, make / EXE)
    for folder, source in kernels.items():
        (make / "kernels" / folder).mkdir()
        shutil.copy2(BIN / source / LIBRARY, make / "kernels" / folder / LIBRARY)
        if model := MODELS.get(folder.replace("_", "-")):
            (make / "kernels" / folder / "model.json").write_text(json.dumps(model))
    return make


def make_server(name, build, listed):
    """Packs a server with a list of kernels and unpacks it, as a download is"""
    (TEMP / f"{name}.json").write_text(json.dumps(listed))
    tool("package.py", build, "--private-ok", "--out", TEMP / name, "--list", TEMP / f"{name}.json")
    archive = next(p for p in (TEMP / name).iterdir() if p.suffix != ".sha256")
    if WINDOWS:
        zipfile.ZipFile(archive).extractall(TEMP / name / "unpacked")
    else:
        tarfile.open(archive).extractall(TEMP / name / "unpacked", filter="tar")
    return next((TEMP / name / "unpacked").iterdir())


def read_archive(data):
    if WINDOWS:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return {n: z.read(n) for n in z.namelist()}
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        return {m.name: t.extractfile(m).read() for m in t if m.isfile()}


def write_archive(files):
    out = io.BytesIO()
    if WINDOWS:
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in files.items():
                z.writestr(name, data)
    else:
        with tarfile.open(fileobj=out, mode="w:gz") as t:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
    return out.getvalue()


def with_package(data, name, **changes):
    """A kernel's archive with something else in its package.json"""
    files = read_archive(data)
    file = f"{name}/package.json"
    return write_archive({**files, file: json.dumps({**json.loads(files[file]), **changes}).encode()})


def make_kernels():
    """Packs this build's kernels and makes the list of them. One archive of nano5 is left out of it: a newer version."""
    build = make_build("build", {"fake": "kernels/fake", "fake_full": "kernels/fake_full", **{k: f"install_test/{k}-1.2.3" for k in ("qwen4", "nano5", "cascade3")}})
    newer = make_build("newer", {"nano5": "install_test/nano5-1.10.0"})
    makes = [threading.Thread(target=tool, args=("package.py", b, "--kernel", "all", "--private-ok", "--out", TEMP / "dist")) for b in (build, newer)]
    [m.start() for m in makes], [m.join() for m in makes]
    file = TEMP / "kernels.json"
    for name in ("fake-full-1.0.0", "qwen4-1.2.3", "nano5-1.2.3", "cascade3-1.2.3", "nano5-1.10.0"):
        archive = next(p for p in (TEMP / "dist").glob(f"Nibbler-Kernel-{name}-*") if p.suffix != ".sha256")
        if name.startswith("fake"):   # an example has no repository of its own, and so no commit
            archive.write_bytes(with_package(archive.read_bytes(), "fake-full", commit=COMMIT))
        Hub.files[f"/kernels/{archive.name}"] = archive.read_bytes()
        listed = json.loads(file.read_text()) if file.exists() else None
        tool("kernel_list.py", "--list", file, "add", archive, "--repository", "https://kernels.example/" + name.rsplit("-", 1)[0],
             "--url", f"http://127.0.0.1:{hub.server_port}/shipped/kernels")
    return build, listed, json.loads(file.read_text())


def entry(listed, name):
    return next(k for k in listed["kernels"] if k["name"] == name)


def release(listed, name):
    """The newest release of a kernel and its package for this computer"""
    r = entry(listed, name)["releases"][0]
    return r, r["packages"][PLATFORM]


def seal(package):
    """Writes SHA256SUMS again after a change"""
    files = sorted(p for p in package.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (package / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(package).as_posix()}\n" for p in files), newline="\n")


def powershell():
    """PowerShell 7 where it starts, as the .cmd files choose it: the store's version does not for a login over SSH."""
    try:
        subprocess.run(["pwsh", "-NoProfile", "-Command", "exit"], check=True, capture_output=True, timeout=30)
        return "pwsh"
    except (OSError, subprocess.SubprocessError):
        return "powershell.exe"


SHELL = powershell() if os.name == "nt" else ""


class Place:
    """An installation in a folder of its own and the scripts that change it. Windows PowerShell 5.1 or PowerShell 7 runs
    them (shell); on Linux it is always bash."""

    def __init__(self, name, shell="powershell.exe", package=None):
        self.name, self.home, self.text = name.replace(" ", "-"), TEMP / name, ""
        group.place = self
        self.root = self.home / "the s\u00e9rver"   # a space and an accent, as in many a user's path
        self.package = package or PACKAGE
        self.earlier = self.home / "earlier"
        self.earlier.mkdir(parents=True)
        self.shell = shell
        # Whatever is not on this computer is asked for through a proxy that says no
        self.env = {**{k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}, "https_proxy": f"http://127.0.0.1:{hub.server_port}",
                    "NIBBLER_KERNEL_LIST": f"http://127.0.0.1:{hub.server_port}/{self.name}/kernels.json", "NIBBLER_HF_BASE": f"http://127.0.0.1:{hub.server_port}/{self.name}", "NIBBLER_GPU": "nvidia:12.1,65536", "NIBBLER_NO_PAUSE": "1",
                    "NIBBLER_START_MENU": str(self.home / "menu"), "XDG_CONFIG_HOME": str(self.home / "config"), "PYTHONUTF8": "1"}
        self.list = copy.deepcopy(LIST)
        self.publish()

    def publish(self):
        """Puts this installation's own list where it looks for it, with the archives under its own address"""
        text = json.dumps(self.list).replace("/shipped/kernels/", f"/{self.name}/kernels/")
        Hub.files[f"/{self.name}/kernels.json"] = text.encode()

    def put_archive(self, kernel, data):
        """Another archive for a kernel of this installation's list, with the checksum of what it is"""
        package = release(self.list, kernel)[1]
        package.update(size=len(data), sha256=hashlib.sha256(data).hexdigest(), url=f"http://127.0.0.1:{hub.server_port}/{self.name}/kernels/{kernel}.own")
        Hub.files[f"/{self.name}/kernels/{kernel}.own"] = data
        self.publish()

    def change_model(self, kernel, **changes):
        """Another model.json for a kernel, on this installation's list and in the archive"""
        r, package = release(self.list, kernel)
        r["model"].update(changes)
        files = read_archive(Hub.files["/kernels/" + package["url"].rsplit("/", 1)[1]])
        self.put_archive(kernel, write_archive({**files, f"{kernel}/model.json": json.dumps(r["model"]).encode()}))

    def run(self, script, *args, env=None, answers=None, cmd=False, **options):
        """Runs a script; options as install(models="qwen4", dry_run=True) are written as the system's scripts take them."""
        words = [str(a) for a in args]
        for name, value in options.items():
            if value is None:
                continue
            values = value if isinstance(value, list) else [value]
            if WINDOWS:
                flag = "-" + name.title().replace("_", "")
                words += [flag] if value is True else [flag, ";".join(map(str, values))]
            else:
                flag = "--" + name.replace("_", "-")
                words += [flag] if value is True else [w for v in values for w in (flag, str(v))]
        if not WINDOWS:
            command = [f"{script}.sh", *words]
        elif cmd:
            command = [f"{script}.cmd", *words]
        else:
            command = [self.shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", f"{script}.ps1", *words]
        more = {"input": answers} if answers is not None else {"stdin": subprocess.DEVNULL}
        r = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", timeout=90,
                           env={k: v for k, v in {**self.env, **({"NIBBLER_ASK": "1"} if answers is not None else {}), **(env or {})}.items() if v is not None},
                           cwd=self.home, **more)
        self.text = r.stdout
        return r.returncode

    def install(self, *args, **options):
        return self.run(self.package / "install", *args, root=self.root, earlier_in=self.earlier, **{"no_start": True, **options})

    def change(self, *args, **options):
        """The installation's own copy of the installer"""
        return self.run(self.root / "install", *args, root=self.root, earlier_in=self.earlier, **{"no_start": True, **options})

    def loads(self, name=None):
        """What this installation asked the web server for so far: the ranges of one file, or all model files"""
        return [r if name else n for place, n, r in Hub.log if place == self.name and (name == n if name else not n.startswith(("kernels.json", "Nibbler-Kernel-")))]

    def kernel(self, name):
        """The version of an installed kernel, as its package.json says"""
        file = self.root / "bin" / "kernels" / name / "package.json"
        return json.loads(file.read_text())["version"] if file.is_file() else None

    def kernels(self):
        return sorted(p.name for p in (self.root / "bin" / "kernels").iterdir())

    @property
    def settings(self):
        return json.loads((self.root / "settings.json").read_text(encoding="utf-8"))

    def model(self, name):
        return next((m for m in self.settings["models"] if m["name"] == name), None)

    def port(self):
        return int(re.findall(r"listening on http://\S+:(\d+)", (self.root / "logs" / "server.log").read_text())[-1])

    def ask(self, path, body=None, key=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port(), timeout=100)
        c.request("POST" if body else "GET", path, json.dumps(body) if body else None, {"Authorization": f"Bearer {key}"} if key else {})
        r = c.getresponse()
        return r.status, r.read()


def menu_of(p, place="Programs/Nibbler"):
    folder = p.home / "menu" / place
    return sorted(f.name for f in folder.iterdir()) if folder.is_dir() else []


def path_of(p):
    return pathlib.Path(p).as_posix()


# ---- The tests ----------------------------------------------------------------------------------------------------

def package():
    names = {p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*") if p.is_file()}
    end = "ps1 cmd" if WINDOWS else "sh"
    expected = {f"{s}.{e}" for s in ("install", "uninstall", "start-nibbler", "stop-nibbler") for e in end.split()} | {
        f"bin/{EXE}", *(f"bin/kernels/fake-full/{n}" for n in (LIBRARY, "model.json", "package.json")), "package.json", "SHA256SUMS", "LICENSE",
        "THIRD-PARTY-NOTICES.md", "INSTALL.txt", "kernels.json", "installer/earlier-settings.json", *(f"installer/{n}" for n in (
            ("common.ps1", "gpus.ps1", "kernels.ps1") if WINDOWS else ("common.sh", "common.py", "gpus.py", "kernels.py", "models.py")))}
    check(expected == names, "the package has all its files and no others", expected ^ names)
    info = json.loads((PACKAGE / "package.json").read_text())
    check(PACKAGE.name == f"Nibbler-{info['version']}-{info['platform']}" and info["kernels"] == [{"name": "fake-full", "version": "1.0.0"}]
          and info["interface"] == release(LIST, "fake-full")[0]["interface"], "package.json names the version, the interface, the platform and the default kernel", info)
    r = subprocess.run([sys.executable, "-IB", ROOT / "tools" / "package.py", BIN, "--private-ok", "--out", TEMP / "none"], capture_output=True, text=True)
    check("fake" not in r.stdout and (r.returncode == 0 or "the default kernel, is not in" in r.stderr), "no package without the default kernel", r.stdout + r.stderr)
    wrong = make_build("wrong", {"nano5": "install_test/nano5-1.2.3"})
    (wrong / "kernels/nano5/model.json").write_text(json.dumps({**MODELS["nano5"], "gpus": ["12.1"]}))
    r = subprocess.run([sys.executable, "-IB", ROOT / "tools" / "package.py", wrong, "--kernel", "nano5", "--private-ok", "--out", TEMP / "none"], capture_output=True, text=True)
    check(r.returncode == 1 and "'12.1' is no graphics card" in r.stderr, "nor a kernel whose model.json writes a graphics card wrongly", r.stdout + r.stderr)
    if not WINDOWS:
        check(all(os.access(PACKAGE / n, os.X_OK) for n in ("install.sh", f"bin/{EXE}")), "programs and scripts can be run")


def fresh():
    p = Place("fresh", SHELL)
    code = p.install(models="fake-full", dry_run=True)
    check(code == 0 and "nothing was changed" in p.text and "Download Model of fake-full" in p.text and "L 1" in p.text and not p.root.exists(),
          "a dry run says what would be done, with the license, and does nothing", p.text)
    code = p.install(unattended=True)
    check(code == 0 and "No model is installed yet" in p.text and (p.root / "bin" / EXE).is_file() and not (p.root / "settings.json").exists(),
          "without a choice of models only the program is installed", p.text)
    code = p.run(p.root / "start-nibbler")
    check(code == 1 and "no settings.json yet" in p.text, "a start without a model says what to do", p.text)
    code = p.change(models="none", port=18430)
    check(code == 0 and p.settings["port"] == 18430 and p.settings["models"] == [] and "at the start" not in p.text,
          "a port is kept for later", p.text)
    code = p.change(models="fake-full", port=18431)
    s = p.settings
    check(code == 0 and list(s) == ["port", "store", "defaultModel", "models"] and s["port"] == 18431 and s["defaultModel"] == "fake-full"
          and s["store"] == path_of(p.root / "store"), "a model is added by the installation's own installer", p.text)
    check(not p.loads("kernels.json"), "for a kernel that is there nobody needs the list")
    check(p.model("fake-full") == {"name": "fake-full", "dir": path_of(p.root / "models/full"), "kernel": "fake-full",
                                   "options": {"slots": 2, "systemFile": path_of(p.root / "models/words/system.txt"), "effort": "low"}},
          "the settings have the model's folder, the parts and the options that go with them", s)
    checked = json.loads((p.root / "models" / ".verified.json").read_text())
    check(sorted(checked) == ["full/config.json", "full/data.bin", "words/system.txt"] and not list(p.root.rglob("*.part")), "the files are checked and complete", checked)
    if WINDOWS:
        check(menu_of(p) == ["Nibbler Dashboard.url", "Start Nibbler.lnk", "Stop Nibbler.lnk", "Uninstall Nibbler.lnk"], "the Start menu has the shortcuts", menu_of(p))
    n = len(p.loads())
    before = (p.root / "settings.json").read_bytes()
    code = p.install(models="fake-full", without="fake-full/words", unattended=True)
    check(code == 0 and len(p.loads()) == n and (p.root / "settings.json").read_bytes() == before, "a second run downloads and changes nothing", p.text)
    code = p.run(p.root / "uninstall", dry_run=True)
    check(code == 0 and "would remove" in p.text and (p.root / "bin").is_dir(), "a dry run of the uninstaller removes nothing", p.text)
    (p.root / "mine.txt").write_text("mine")
    code = p.run(p.root / "uninstall", unattended=True, cmd=True)
    left = {f.relative_to(p.root).as_posix() for f in p.root.rglob("*") if f.is_file()}
    check(code == 0 and left == {"mine.txt", "models/.verified.json", "models/full/config.json", "models/full/data.bin", "models/words/system.txt"},
          "the uninstaller keeps the models and what is not its own", (p.text, left))
    (p.root / "mine.txt").unlink()
    if WINDOWS:
        check(not (p.home / "menu" / "Programs" / "Nibbler").exists(), "the shortcuts are gone")


def again():
    p = Place("again")
    put_part(p.root / "models" / "full", "fake-full")
    code = p.install(models="fake-full")
    check(code == 1 and "is not empty and holds no installation" in p.text, "a folder with other things in it is refused", p.text)
    shutil.move(p.root / "models", p.home / "models")
    check(p.install(unattended=True) == 0, "the program alone", p.text)
    shutil.rmtree(p.root / "models")
    shutil.move(p.home / "models", p.root / "models")
    n = len(p.loads("data.bin"))
    code = p.install(models="fake-full", without="fake-full/words")
    options = p.model("fake-full")["options"]
    check(code == 0 and len(p.loads("data.bin")) == n and "checking full/data.bin" in p.text, "model files of an earlier installation are taken up", p.text)
    check(options == {"slots": 2, "shout": True}, "a part that is left out leaves its options", options)
    code = p.install(**{"with": "fake-full/words"})
    options = p.model("fake-full")["options"]
    check(code == 0 and options == {"slots": 2, "systemFile": path_of(p.root / "models/words/system.txt"), "effort": "low"}
          and (p.root / "models/words/system.txt").is_file(), "a part can be added later", (p.text, options))
    code = p.run(p.root / "uninstall", unattended=True, remove_models=True)
    check(code == 0 and not p.root.exists(), "with the models nothing is left", p.text)


def update():
    """The server runs while it is updated, another server beside it"""
    p = Place("update", SHELL)
    other = p.home / "other"
    shutil.copytree(PACKAGE / "bin", other / "bin")
    put_part(p.home / "mine", "fake-full")
    code = p.install(model_dir=f"fake-full={p.home / 'mine'}", without="fake-full/words", port=18432, no_start=True)
    s = p.settings
    s.update(port=0, apiKey="open sesame", thinkingLoop=99)
    s["models"][0]["name"] = "my own"
    s["models"][0]["options"] = {"context": 8192, "roundMs": 20}
    s["defaultModel"] = "my own"
    text = json.dumps(s).encode()   # in a form the installer would not write
    (p.root / "settings.json").write_bytes(text)
    code = p.run(p.root / "start-nibbler")
    check(code == 0 and "is ready on" in p.text and "open sesame" not in p.text, "the server starts", p.text)
    status, models = p.ask("/v1/models", key="open sesame")
    check(status == 200 and b"my own" in models, "and serves the model", models)
    code = p.run(p.root / "start-nibbler")
    check(code == 0 and "already running" in p.text, "a second start finds it running", p.text)
    beside = subprocess.Popen([other / "bin" / EXE, "--port", "0", "--store", other, "--model", p.home / "mine", "--kernels", other / "bin" / "kernels"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=0x08000000 if WINDOWS else 0)
    try:
        # A kernel of the user's own, and one of the list that somebody put there by hand
        extra = p.root / "bin" / "kernels" / "test"
        extra.mkdir()
        shutil.copy2(BIN / "table_test" / "test" / LIBRARY, extra / LIBRARY)
        shutil.copytree(BIN / "install_test" / "nano5-1.2.3", p.root / "bin" / "kernels" / "nano5")
        p.list = copy.deepcopy(NEWER)
        p.publish()
        newer = p.home / PACKAGE.name
        shutil.copytree(PACKAGE, newer)
        info = json.loads((newer / "package.json").read_text())
        info.update(version="9.8.7")
        (newer / "package.json").write_text(json.dumps(info))
        seal(newer)
        p.package = newer

        answers = []
        chat = {"messages": [{"role": "user", "content": "!slow 300\n!say " + "words " * 1000}], "max_tokens": 4000}   # minutes, unless it is stopped
        writer = threading.Thread(target=lambda: answers.append(p.ask("/v1/chat/completions", chat, "open sesame")))
        writer.start()
        end = time.time() + 10
        while time.time() < end and not json.loads(p.ask("/v1/status", key="open sesame")[1])["activity"]["in_flight"]:
            time.sleep(0.02)
        code = p.run(p.root / "stop-nibbler")
        check(code == 1 and "answering 1 request" in p.text, "a server at work is not stopped", p.text)
        code = p.install(unattended=True)
        check(code == 1 and "answering 1 request" in p.text and json.loads((p.root / "package.json").read_text())["version"] != "9.8.7",
              "nor updated", p.text)
        old = p.port()
        code = p.install(unattended=True, force=True)
        writer.join()
        check(code == 0 and "to 9.8.7" in p.text and "is ready on" in p.text, "with force it is updated and started again", p.text)
        check((p.root / "settings.json").read_bytes() == text, "the settings are the same to the byte")
        check((extra / LIBRARY).is_file() and p.kernel("nano5") == "1.10.0" and "Update the kernel nano5 1.2.3 to 1.10.0" in p.text,
              "the user's kernel stays as it is, the one of the list gets its newest version", p.text)
        check(p.port() != old and p.ask("/v1/models", key="open sesame")[0] == 200, "the new server answers")
        code = p.run(p.root / "stop-nibbler")
        check(code == 0 and "has stopped" in p.text and "stopping" in (p.root / "logs/server.log").read_text(), "it stops the clean way", p.text)
        check(beside.poll() is None, "the server beside it still runs")
        code = p.run(p.root / "stop-nibbler")
        check(code == 0 and "not running" in p.text, "a second stop has nothing to do", p.text)
        s["models"][0]["options"]["nonsense"] = 1
        s["port"] = "x"
        (p.root / "settings.json").write_text(json.dumps(s))
        code = p.run(p.root / "start-nibbler")
        check(code == 1 and "ended while starting" in p.text and "port" in p.text, "a start that fails shows the server's reason", p.text)
    finally:
        beside.kill()
        p.run(p.root / "stop-nibbler", force=True)


def downloads():
    p = Place("downloads", SHELL)
    url = f"/{REPO}/resolve/{COMMIT}/fake-full/full/data.bin"
    # Its own copies of the files, so that other groups' downloads do not meet the faults
    package = p.home / PACKAGE.name
    shutil.copytree(PACKAGE, package)
    file = package / "bin/kernels/fake-full/model.json"
    m = json.loads(file.read_text())
    for f in m["parts"][0]["files"]:
        Hub.files[f"/{REPO}/resolve/{COMMIT}/faulty/{f['name']}.x"] = Hub.files[f"/{REPO}/resolve/{COMMIT}/{f['path']}"]
        f["path"] = f"faulty/{f['name']}.x"
    file.write_text(json.dumps(m))
    seal(package)
    p.package = package
    url = f"/{REPO}/resolve/{COMMIT}/faulty/data.bin.x"
    data = p.root / "models/full/data.bin"
    good = Hub.files[url]

    Hub.faults[url] = ["cut"]
    code = p.install(models="fake-full")
    part = data.with_name("data.bin.part")
    check(code == 1 and "goes on where it stopped" in p.text and part.is_file() and not data.exists() and not (p.root / "settings.json").exists(),
          "a download that breaks off fails and keeps what it has", p.text)
    code = p.install(models="fake-full")
    check(code == 0 and p.loads("data.bin.x")[-1] == f"bytes={len(good) // 2}-" and data.read_bytes() == good and not part.exists(),
          "the next run goes on there", (p.text, p.loads("data.bin.x")))

    data.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    Hub.faults[url] = ["garble"]
    code = p.install(models="fake-full")
    check(code == 0 and "is damaged" in p.text and "arrived damaged" in p.text and data.read_bytes() == good, "a damaged file is replaced, a damaged download repeated", p.text)

    data.unlink()
    part.write_bytes(b"x" * 1000)
    code = p.install(models="fake-full")
    check(code == 0 and data.read_bytes() == good and p.loads("data.bin.x")[-2:] == ["bytes=1000-", None], "a wrong beginning is thrown away", (p.text, p.loads("data.bin.x")))

    data.unlink()
    Hub.faults[url] = ["garble", "garble"]
    code = p.install(models="fake-full")
    check(code == 1 and "damaged twice" in p.text and not data.exists() and not part.exists(), "a file that never arrives whole is not installed", p.text)


def folders():
    p = Place("folders")
    mine = put_part(p.home / "my models" / "any name", "qwen4")
    drafter = put_part(p.home / "my models" / "dflash2", "qwen4", 1)
    side = put_part(p.home / "side", "qwen4", 2)
    before, n = listing(p.home / "my models"), len(p.loads())
    code = p.install(model_dir=[f"qwen4={mine}", f"qwen4/w4={side}"])
    check(code == 0 and p.model("qwen4") == {"name": "qwen4", "dir": path_of(mine), "kernel": "qwen4", "options": {
        "context": 196608, "drafter": path_of(drafter), "w4File": path_of(side / "dense.bin")}}, "folders somebody has are used where they are", (p.text, p.settings))
    check(listing(p.home / "my models") == before and len(p.loads()) == n and not any((p.root / "models").iterdir()), "nothing is copied, changed or downloaded")
    (mine / "a.bin").write_bytes(b"another version")
    code = p.install(models="nano5", model_dir=f"nano5={put_part(p.home / 'nano', 'nano5')}", verify=True, default_model="nano5")
    check(code == 0 and p.settings["defaultModel"] == "nano5" and "trunk4" not in p.model("nano5")["options"], "a second model is added and made the default", p.text)
    code = p.install(model_dir=f"qwen4={p.home / 'nowhere'}")
    check(code == 1 and "there is no" in p.text, "a folder that is not there is refused", p.text)
    code = p.install(models="cascade3", env={"NIBBLER_GPU": "nvidia:8.9,8188"})
    check(code == 1 and "of this kind: NVIDIA, compute capability 12.1; this computer has: NVIDIA, compute capability 8.9." in p.text, "a model for another card is refused", p.text)
    code = p.install(models="nothing")
    check(code == 1 and "There is no kernel nothing. There are: fake-full, " in p.text, "so is a kernel nobody has", p.text)


def refusals():
    p = Place("refusals")
    bad = p.home / PACKAGE.name
    shutil.copytree(PACKAGE, bad)
    p.package = bad
    with open(bad / "LICENSE", "a") as f:
        f.write("more")
    code = p.install(models="fake-full")
    check(code == 1 and "The package is damaged" in p.text and not p.root.exists(), "a damaged package is refused", p.text)
    info = json.loads((bad / "package.json").read_text())
    (bad / "package.json").write_text(json.dumps({**info, "platform": "mac-arm64"}))
    seal(bad)
    code = p.install()
    check(code == 1 and "This package is for mac-arm64" in p.text, "so is one for another system", p.text)
    p.root.mkdir()
    (p.root / "package.json").write_text('{"name": "something-else"}')
    p.package = PACKAGE
    code = p.install()
    check(code == 1 and "holds another program" in p.text, "another program's folder is refused", p.text)
    code = p.run(PACKAGE / "uninstall", root=p.root, unattended=True)
    check(code == 1 and (p.root / "package.json").is_file(), "the uninstaller refuses it too", p.text)
    shutil.rmtree(p.root)
    if WINDOWS:
        code = p.install(dry_run=True, cmd=True)
        check(code == 0 and "dry run" in p.text, "install.cmd passes the options on", p.text)


def adding():
    p = Place("adding", SHELL)
    theirs = p.home / "theirs"
    theirs.mkdir()
    shutil.copy2(BIN / "table_test" / "test" / LIBRARY, theirs / LIBRARY)
    (p.home / "testmodel").mkdir()
    (p.home / "testmodel" / "model").write_text("")
    code = p.install(add_kernel=theirs, model_dir=f"test={p.home / 'testmodel'}")
    check(code == 0 and "nobody of this project has looked at it" in p.text and (p.root / "bin/kernels/test" / LIBRARY).is_file()
          and p.model("test")["dir"] == path_of(p.home / "testmodel"), "a kernel somebody else made is added when it is named", p.text)
    archive = p.home / "kernel.archive"
    info = {"name": "nibbler-kernel", "kernel": "test", "version": "1", "interface": release(LIST, "fake-full")[0]["interface"]}
    inner = {f"inner/{LIBRARY}": (theirs / LIBRARY).read_bytes(), "inner/package.json": json.dumps(info).encode()}
    bad = json.dumps(model_json("test", {}, model_file("test", "../out", {"model": b"m"}, name="model"))).encode()
    archive.write_bytes(write_archive({**inner, "inner/model.json": bad}))
    code = p.change(add_kernel=archive)
    check(code == 1 and "no plain name" in p.text and p.kernels() == ["fake-full", "test"], "its model.json cannot lead out of the models folder", p.text)
    archive.write_bytes(write_archive({**inner, "../out.txt": b"out"}))
    code = p.change(add_kernel=archive)
    check(code == 1 and "lead out of its folder" in p.text and not list(p.home.rglob("out.txt")), "nor can its archive", p.text)
    archive.write_bytes(write_archive({**inner, "inner/package.json": json.dumps({**info, "interface": 99}).encode()}))
    code = p.change(add_kernel=archive)
    check(code == 1 and "version 99 of the kernel interface" in p.text, "one for another server is refused", p.text)
    code = p.change(add_kernel=BIN / "border" / "version")
    check(code == 1 and "The server cannot use the kernel" in p.text and "of the kernel interface" in p.text, "also when only the kernel file says so", p.text)
    archive.write_bytes(write_archive(inner))
    code = p.change(add_kernel=archive, answers="n\n")
    check(code == 1 and "Nothing was changed" in p.text and p.kernel("test") is None, "the question can be answered with no", p.text)
    code = p.change(add_kernel=archive)
    check(code == 0 and p.kernel("test") == "1", "its package.json comes along", p.text)

    # The list's own file, and others with a name of the list
    package = release(p.list, "nano5")[1]
    data = Hub.files["/kernels/" + package["url"].rsplit("/", 1)[1]]
    archive.write_bytes(data)
    code = p.change(add_kernel=archive)
    check(code == 0 and p.kernel("nano5") == "1.2.3" and "which is on the list" in p.text and "nobody" not in p.text, "a file with the list's checksum is one of the list", p.text)
    archive.write_bytes(with_package(data, "nano5", note="changed"))
    code = p.change(add_kernel=archive, dry_run=True)
    check(code == 1 and "and so does one on the list of kernels" in p.text, "any other file cannot have a name of the list", p.text)
    p.list["kernels"] = [k for k in p.list["kernels"] if k["name"] != "fake-full"]
    p.publish()
    code = p.change(add_kernel=p.root / "bin/kernels/fake-full")
    check(code == 1 and "so does the server's own" in p.text, "nor the name of the server's own", p.text)


def fetching():
    """Kernels that come with a model"""
    p = Place("fetching", SHELL)
    code = p.install(models="cascade3", dry_run=True)
    check(code == 0 and re.search(r"Install the kernel cascade3 1\.2\.3 \(\d+\.\d MB\)\n", p.text) and not p.root.exists(), "a dry run names the kernel a model needs", p.text)
    name = release(p.list, "cascade3")[1]["url"].rsplit("/", 1)[1]
    url = f"/{p.name}/kernels/{name}"
    Hub.faults[url] = ["garble"]
    code = p.install(models="cascade3")
    check(code == 1 and "arrived damaged" in p.text and not p.root.exists(), "a damaged archive changes nothing", p.text)
    code = p.install(models="cascade3")
    files = {f"cascade3/{f.name}": f.read_bytes() for f in (p.root / "bin/kernels/cascade3").iterdir()}
    check(code == 0 and files == read_archive(Hub.files[f"/kernels/{name}"]) and p.model("cascade3")["dir"] == path_of(p.root / "models/cascade-3"),
          "a model brings its kernel along, with all files of the archive", (p.text, list(files)))
    n = len(p.loads(name))
    code = p.change(models="cascade3", port=18433)
    check(code == 0 and len(p.loads(name)) == n and p.settings["port"] == 18433, "a kernel that is there is not downloaded again", p.text)

    data = Hub.files[f"/kernels/{name}"]
    p.put_archive("qwen4", data)
    code = p.change(models="qwen4")
    check(code == 1 and "has another one in it: cascade3 1.2.3" in p.text and "qwen4" not in p.kernels(), "an archive with another kernel than the list says is refused", p.text)
    qwen = Hub.files["/kernels/" + release(LIST, "qwen4")[1]["url"].rsplit("/", 1)[1]]
    p.put_archive("qwen4", write_archive({**read_archive(qwen), "../../out.txt": b"out"}))
    code = p.change(models="qwen4")
    check(code == 1 and "lead out of its folder" in p.text and not list(TEMP.rglob("out.txt")), "so is one with names that lead elsewhere", p.text)
    p.put_archive("qwen4", with_package(qwen, "qwen4", interface=99))
    code = p.change(models="qwen4")
    check(code == 1 and "version 99 of the kernel interface" in p.text and "qwen4" not in p.kernels(), "and one for another server", p.text)


def lists():
    """The list itself: which one is used, and what is wrong with it"""
    p = Place("lists")
    n = len(Hub.log)
    code = p.install(models="qwen4", env={"NIBBLER_KERNEL_LIST": None})
    asked = [path for place, path, _ in Hub.log[n:] if place == "connect" and "githubusercontent" in path]
    check(code == 0 and asked and p.text.count("cannot be had") == 1 and "The copy that came with the server is used" in p.text and p.kernel("qwen4") == "1.2.3",
          "without a connection the list that came with the server is used", p.text)
    code = p.change(models="nano5", env={"NIBBLER_KERNEL_LIST": p.env["NIBBLER_KERNEL_LIST"] + ".gone"})
    check(code == 1 and "NIBBLER_KERNEL_LIST" in p.text and "cannot be used" in p.text and p.kernels() == ["fake-full", "qwen4"], "a list that is named and not there is an error", p.text)
    code = p.change(models="nothing", env={"NIBBLER_KERNEL_LIST": str(ROOT / "kernels.json")})
    names = [k["name"] for k in json.loads((ROOT / "kernels.json").read_text(encoding="utf-8"))["kernels"]]
    check(code == 1 and all(n in p.text.split("There are:")[1] for n in names) and "left out" not in p.text, "every entry of this repository's list can be read", p.text)
    mine = p.home / "my list.json"
    for text, why in (("{", "cannot be read as JSON"), ('{"format": 2, "kernels": []}', "not a list of kernels in format 1"), ("[]", "not a list of kernels in format 1")):
        mine.write_text(text)
        code = p.change(models="nano5", env={"NIBBLER_KERNEL_LIST": str(mine)})
        check(code == 1 and why in p.text, f"so is one that is none: {text}", p.text)
    code = p.change(models="nano5", env={"NIBBLER_KERNEL_LIST": "http://lists.example/kernels.json"})
    check(code == 1 and "no address to download from" in p.text, "and an address without encryption", p.text)

    # Entries that cannot be right are left out, the others are used
    broken = copy.deepcopy(LIST)
    sample = entry(broken, "cascade3")
    for name, where, value in (("../up", "name", "../up"), ("ftp", "url", "ftp://127.0.0.1/x"), ("plain", "url", "http://127.0.0.1.example/x"),
                               ("sum", "sha256", "12"), ("size", "size", "big"), ("version", "version", "1.0/..")):
        k = json.loads(json.dumps(sample).replace("cascade3", name))
        k["name"] = name
        r = k["releases"][0]
        if where != "name":
            (r if where == "version" else r["packages"][PLATFORM])[where] = value
        broken["kernels"].insert(0, k)
    broken["kernels"] += [{"name": "bare"}, "word", copy.deepcopy(sample)]
    k = json.loads(json.dumps(sample).replace("cascade3", "outside"))
    k["releases"][0]["model"]["parts"][0]["folder"] = "../models"
    broken["kernels"].append(k)
    mine.write_text(json.dumps(broken))
    code = p.change(models="nano5", env={"NIBBLER_KERNEL_LIST": str(mine)})
    out = re.findall(r"The entry '(.*?)' of the list of kernels is left out", p.text)
    check(code == 0 and p.kernel("nano5") == "1.2.3" and [o for o in out if o not in ("", "word")] == ["version", "size", "sum", "plain", "ftp", "../up", "bare", "cascade3", "outside"]
          and len(out) == 10, "broken entries are left out with a word, the others count", (p.text, out))


def fitting():
    """Kernels that are not for this computer or this server"""
    p = Place("fitting", SHELL)
    other = "linux-x64" if PLATFORM != "linux-x64" else "win-arm64"
    r = release(p.list, "cascade3")[0]
    r["packages"] = {other: r["packages"][PLATFORM]}
    release(p.list, "qwen4")[0]["model"]["gpus"] = ["nvidia:99.9"]
    release(p.list, "nano5")[0]["interface"] = 99
    p.publish()
    code = p.install(answers="0\ny\n")
    lines = re.findall(r"Not for this computer: Model of (\w+) \((.*)\)\n", p.text)
    check(code == 0 and [n for n, _ in lines] == ["qwen4", "nano5", "cascade3"] and "99.9; this computer has: NVIDIA, compute capability 12.1" in lines[0][1]
          and "newer version of the server" in lines[1][1] and f"no version of its kernel for {PLATFORM}" in lines[2][1] and "  2  " not in p.text,
          "the question offers what runs here and names the rest in a line each", p.text)
    for name, why in (("qwen4", "does not run on this computer"), ("nano5", "newer version of the server"), ("cascade3", f"no version of its kernel for {PLATFORM}")):
        code = p.change(models=name)
        check(code == 1 and why in p.text and p.kernels() == ["fake-full"], f"{name} is refused by name too", p.text)
    code = p.change(models="all", dry_run=True)
    check(code == 0 and "Add the model fake-full" in p.text and "Install the kernel" not in p.text, "all are those that run here", p.text)
    code = p.change(models="qwen4", env={"NIBBLER_GPU": "none"}, dry_run=True)
    check(code == 0 and "No NVIDIA or AMD graphics card" in p.text, "where no graphics card is known, nothing is refused for it", p.text)
    code = p.change(models="qwen4", force=True)
    check(code == 0 and p.kernel("qwen4") == "1.2.3", "with force it does not count either", p.text)


def cards():
    """Models for the graphics cards of several makers, and computers that have such cards"""
    p = Place("cards", SHELL)
    need = lambda gpu, ram=1: {"gpu_gib": gpu, "ram_gib": ram}
    model, drafter = copy.deepcopy(MODELS["cascade3"]["parts"])
    p.change_model("nano5", gpus=["amd:gfx1151"], memory_on={"amd:gfx1151": need(9000)})
    p.change_model("cascade3", gpus=["amd:gfx1103", "nvidia:8.9"], memory_on={"amd:gfx1103": need(7), "nvidia:8.9": need(6)},
                   parts=[model, {**drafter, "recommended": True, "gpus": ["amd:gfx1103"]}])
    amd = {"NIBBLER_GPU": "amd:gfx1151,65536"}
    code = p.install(answers="0\ny\n", env=amd)
    others = re.findall(r"Not for this computer: Model of ([\w-]+) \((.*)\)\n", p.text)
    check(code == 0 and re.findall(r"\n  \d  Model of ([\w-]+)", p.text) == ["nano5"] and "needs about 9000 GiB of GPU memory with its usual options, and there are 64." in p.text
          and "NVIDIA app" not in p.text, "a computer with an AMD card is offered the model for it, with a word about that card's memory", p.text)
    check([n for n, _ in others] == ["fake-full", "qwen4", "cascade3"] and others[1][1] == "it needs a graphics card of this kind: NVIDIA, compute capability 12.1; this computer has: AMD, gfx1151"
          and "AMD, gfx1103 or NVIDIA, compute capability 8.9;" in others[2][1] and "graphics card was found" not in p.text, "and told which cards the others need", others)
    code = p.change(models="qwen4", env=amd)
    check(code == 1 and "does not run on this computer: it needs a graphics card of this kind: NVIDIA, " in p.text and p.kernels() == ["fake-full"], "one for NVIDIA cards is refused there", p.text)
    code = p.change(models="nano5", env=amd)
    check(code == 0 and p.kernel("nano5") == "1.2.3" and p.model("nano5"), "the one for the card is installed", p.text)

    # Two cards: the first that the model names counts, for the memory and for the parts
    code = p.change(models="cascade3", env={"NIBBLER_GPU": " nvidia:8.9 , 5120; amd:gfx1103,2048"}, dry_run=True)
    check(code == 0 and "about 6 GiB of GPU memory" in p.text and "there are 5." in p.text and "about 7" not in p.text and "cascade-3-dflash2" not in p.text,
          "beside an NVIDIA card the model names, its AMD card does not count", p.text)
    code = p.change(models="cascade3", env={"NIBBLER_GPU": "nvidia:12.1,5120;amd:gfx1103,2048"}, dry_run=True)
    check(code == 0 and "about 7 GiB of GPU memory" in p.text and "there are 2." in p.text and "cascade-3-dflash2" in p.text, "beside one it does not name, it does", p.text)
    code = p.change(models="qwen4", env={"NIBBLER_GPU": "nvidia:8.9,8188;amd:gfx1103,512"})
    check(code == 1 and "this computer has: NVIDIA, compute capability 8.9 and AMD, gfx1103." in p.text, "a refusal names both", p.text)

    # A driver that is too old for the kernels
    code = p.change(models="qwen4", env={"NIBBLER_GPU": "nvidia:12.1,65536,550.54"})
    check(code == 1 and "does not run on this computer: it needs NVIDIA's driver" in p.text and "this computer has 550.54" in p.text and "qwen4" not in p.kernels(),
          "an NVIDIA driver that is too old is refused before the download", p.text)
    code = p.change(models="qwen4", env={"NIBBLER_GPU": "nvidia:12.1,65536,621.47"}, dry_run=True)
    check(code == 0 and "Add the model qwen4" in p.text and "driver" not in p.text, "a newer one is not", p.text)
    code = p.change(models="qwen4", env={"NIBBLER_GPU": "nvidia:12.1,65536,550.54"}, dry_run=True, force=True)
    check(code == 0 and "Add the model qwen4" in p.text, "with force the driver does not count", p.text)

    # Cards of which only the maker is known
    code = p.change(models="cascade3", env={"NIBBLER_GPU": "amd:,512"}, dry_run=True)
    check(code == 0 and p.text.count("It is not known whether Model of cascade3 runs on AMD.") == 1 and "GPU memory" not in p.text and "cascade-3-dflash2" in p.text,
          "with an AMD card of unknown architecture it is not known whether a model for AMD cards runs", p.text)
    code = p.change(models="qwen4", env={"NIBBLER_GPU": "amd:,512"})
    check(code == 1 and "this computer has: AMD." in p.text, "one for NVIDIA cards does not", p.text)
    code = p.change(models="qwen4,cascade3", env={"NIBBLER_GPU": "nvidia:,0;amd:gfx1103,2048"}, dry_run=True)
    check(code == 0 and re.findall(r"The NVIDIA driver does not answer, so it is not known whether Model of (\w+) ", p.text) == ["qwen4"] and "there are 2." in p.text,
          "an NVIDIA card without its driver leaves it open too, unless a model names the other card", p.text)
    if not WINDOWS:
        code = p.change(models="cascade3", env={"NIBBLER_GPU": "amd:gfx1103,0"}, dry_run=True)
        check(code == 0 and "GPU memory" not in p.text, "a card without memory of its own takes the computer's", p.text)
        (p.home / "tools").mkdir()
        (p.home / "tools/nvidia-smi").write_text("#!/bin/sh\necho '8.9, 8188'\necho '[N/A], [N/A]'\n")
        (p.home / "tools/nvidia-smi").chmod(0o755)
        code = p.change(models="qwen4", env={"NIBBLER_GPU": None, "PATH": f"{p.home / 'tools'}:{p.env['PATH']}"})
        check(code == 1 and "this computer has: NVIDIA, compute capability 8.9" in p.text, "NVIDIA's cards are those nvidia-smi names", p.text)

    p.change_model("qwen4", gpus=[])
    for gpu in ("none", "amd:gfx1151,512"):
        code = p.change(models="qwen4", env={"NIBBLER_GPU": gpu}, dry_run=True)
        check(code == 0 and "Add the model qwen4" in p.text and "graphics card" not in p.text, f"a model that names no card runs everywhere: {gpu}", p.text)
    code = p.change(models="cascade3", env={"NIBBLER_GPU": "none"}, dry_run=True)
    check(code == 0 and "No NVIDIA or AMD graphics card was found" in p.text, "for one that does there is a warning when no card is found", p.text)


def write_topology(root):
    """The folders in which Linux describes AMD's cards, for a computer that has some"""
    nodes = {
        0: ("cpu_cores_count 16\ngfx_target_version 0\nvendor_id 0\n", []),
        1: ("gfx_target_version 110501\nvendor_id 4098\ndevice_id 5510\n", [(1, 1 << 30), (2, 3 << 30), (4, 1 << 40)]),
        2: ("gfx_target_version 90010\nvendor_id 4098\n", []),
        3: ("gfx_target_version 120000\nvendor_id 4318\n", [(1, 1 << 30)]),
        4: (None, []),
        10: ("vendor_id 4098\ngfx_target_version 100300\n", [(1, 1 << 29)])}
    for n, (text, banks) in nodes.items():
        node = root / "nodes" / str(n)
        (node / "mem_banks").mkdir(parents=True)
        if text is None:
            (node / "properties").mkdir()   # cannot be read
        else:
            (node / "properties").write_text(text)
        for i, (kind, size) in enumerate(banks):
            (node / "mem_banks" / str(i)).mkdir()
            (node / "mem_banks" / str(i) / "properties").write_text(f"heap_type {kind}\nsize_in_bytes {size}\nflags 0\n")


# Get-Command, Invoke-Quiet and Get-Adapters are replaced: the computer of the test is a made-up one
READ_ADAPTERS = r"""
$ErrorActionPreference = 'Stop'
. $args[0]
$real = @(Get-Adapters)
function Get-Command { @{ Source = 'nvidia-smi.exe' } }
$said = "12.1, 65536`r`n8.9, [N/A]`r`n[N/A], 5`r`n"
function Invoke-Quiet { @{ Out = $said } }
function Get-Adapters {
    @{ Device = 'pci\ven_1002&dev_744c&subsys_1'; Name = 'Big Card'; Memory = 25753026560L }
    @{ Device = 'PCI\VEN_10DE&DEV_2684'; Name = 'Green Card'; Memory = $null }
    @{ Device = 'PCI\VEN_10DE&DEV_2684&SUBSYS_2'; Name = 'Green Card'; Memory = $null }
    @{ Device = 'PCI\VEN_8086&DEV_744C'; Name = 'Of another maker'; Memory = 1L }
    @{ Device = 'PCI\VEN_1002&DEV_744C&SUBSYS_2'; Name = 'Big Card'; Memory = $null }
    @{ Device = 'PCI\VEN_1002&DEV_1586'; Name = 'Small Card'; Memory = [byte[]](0, 0, 0, 32, 0, 0, 0, 0) }
    @{ Device = 'PCI\VEN_1002&DEV_7551'; Name = $null; Memory = [byte[]](0, 0, 0, 64) }
    @{ Device = 'PCI\VEN_1002&DEV_FFFF'; Name = 'New Card'; Memory = $null }
    @{ Device = $null; Name = 'Of no kind'; Memory = $null }
}
$env:NIBBLER_GPU = ''
$show = { , @($_.Id, $_.Name, $_.Gib, (Get-GpuWords $_.Id $_.Name)) }
$gpus = @(Get-Gpus | ForEach-Object $show)
$said = 'NVIDIA-SMI has failed'
ConvertTo-Json -Compress -Depth 4 @{ real = $real.Count; gpus = $gpus; silent = @(Get-Gpus | ForEach-Object $show) }
"""


def write_devices(root):
    """The folders of the PCI devices of a computer: two cards of NVIDIA's of one kind, its sound device, a card of Intel's"""
    for n, (vendor, device, kind) in enumerate((("0x10de", "0x2684", "0x030000"), ("0x10de", "0x2684", "0x030200"), ("0x10de", "0x22ba", "0x040300"),
                                                ("0x8086", "0x4680", "0x030000"), (None, "0x2684", "0x030000"))):
        folder = root / f"0000-0{n}"
        folder.mkdir(parents=True)
        for name, text in (("vendor", vendor), ("device", device), ("class", kind)):
            if text:
                (folder / name).write_text(text + "\n")


def readers():
    """Where the installers find the cards, on made-up computers"""
    if WINDOWS:
        script = TEMP / "adapters.ps1"
        script.write_text(READ_ADAPTERS)
        for shell in dict.fromkeys(("powershell.exe", SHELL)):
            r = subprocess.run([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script, ROOT / "installer/windows/gpus.ps1"], capture_output=True, text=True)
            said = json.loads(r.stdout) if r.returncode == 0 else {}
            check(said.get("gpus") == [
                ["nvidia:12.1", "", 64, "NVIDIA, compute capability 12.1"], ["nvidia:8.9", "", 0, "NVIDIA, compute capability 8.9"],
                ["amd:gfx1100", "Big Card", 25753026560 / (1 << 30), "AMD, gfx1100"], ["amd:gfx1151", "Small Card", 0.5, "AMD, gfx1151"],
                ["amd:gfx1201", "", 1, "AMD, gfx1201"], ["amd:", "New Card", 0, "New Card"]], f"nvidia-smi and the registry, read by {shell}", r.stdout + r.stderr)
            check(said.get("silent") == [["nvidia:", "Green Card", 0, "Green Card"], *said["gpus"][2:]], "the registry has NVIDIA's cards when nvidia-smi says nothing", r.stdout + r.stderr)
    sys.path.insert(0, str(ROOT / "installer" / "linux"))
    import gpus
    write_topology(TEMP / "topology")
    found = gpus.amd(TEMP / "topology")
    check(found == [{"id": "amd:gfx1151", "name": "AMD Radeon gfx1151", "gib": 4}, {"id": "amd:gfx90a", "name": "AMD Radeon gfx90a", "gib": 0},
                    {"id": "amd:gfx1030", "name": "AMD Radeon gfx1030", "gib": 0.5}], "Linux' own description of AMD's cards", found)
    check(gpus.amd(TEMP / "nowhere") == gpus.silent_nvidia(TEMP / "nowhere") == [], "a computer without one")
    write_devices(TEMP / "devices")
    gpus.nvidia = lambda: []
    check(gpus.find(TEMP / "devices", TEMP / "topology") == [{"id": "nvidia:", "name": "", "gib": 0}, *found], "the devices have NVIDIA's cards when nvidia-smi says nothing",
          gpus.find(TEMP / "devices", TEMP / "topology"))
    gpus.nvidia = lambda: gpus.from_text(["nvidia:8.9,8188"])
    check([g["id"] for g in gpus.find(TEMP / "devices", TEMP / "nowhere")] == ["nvidia:8.9"], "and nobody looks there when it does")
    check(gpus.from_text(["none"]) == gpus.from_text(["12.1,65536", ""]) == [] and gpus.from_text(["amd:,512"]) == [{"id": "amd:", "name": "", "gib": 0.5, "driver": ""}], "stand-ins for cards")
    old = [gpus.old_driver(g) for g in gpus.from_text(["nvidia:12.1, 65536, 550.54.15", "nvidia:12.1, 65536, 580.95.05", "nvidia:12.1, 65536", "nvidia:12.1, [N/A], [N/A]"])]
    check(old == [True, False, False, False], "which NVIDIA driver is too old", old)
    check([gpus.words(g, "New Card") for g in ("nvidia:8.9", "amd:gfx1103", "amd:")] == ["NVIDIA, compute capability 8.9", "AMD, gfx1103", "New Card"], "cards in words")


def updating():
    """New versions of kernels, alone and with the server"""
    p = Place("updating")
    code = p.install(models="nano5")
    shutil.copytree(BIN / "table_test" / "test", p.root / "bin" / "kernels" / "test")
    before = (p.root / "settings.json").read_bytes()
    check(code == 0 and p.kernel("nano5") == "1.2.3", "a kernel in its first version", p.text)
    p.list = copy.deepcopy(NEWER)
    p.publish()
    code = p.change(models="nano5")
    check(code == 0 and p.kernel("nano5") == "1.2.3", "a run for something else updates nothing", p.text)
    archive = f"/{p.name}/kernels/" + release(NEWER, "nano5")[1]["url"].rsplit("/", 1)[1]
    Hub.faults[archive] = ["garble"]
    code = p.change(update_kernels=True)
    check(code == 0 and "arrived damaged" in p.text and "nano5 1.2.3 stays as it is" in p.text and p.kernel("nano5") == "1.2.3" and "up to date" not in p.text,
          "a damaged archive leaves the installed version", p.text)
    code = p.change(update_kernels=True, dry_run=True)
    check(code == 0 and "Update the kernel nano5 1.2.3 to 1.10.0" in p.text and p.kernel("nano5") == "1.2.3", "a dry run says what would be updated", p.text)
    code = p.change(update_kernels=True)
    check(code == 0 and p.kernel("nano5") == "1.10.0" and p.kernels() == ["fake-full", "nano5", "test"] and p.kernel("test") is None
          and (p.root / "settings.json").read_bytes() == before, "kernels of the list are updated, others and the settings stay", p.text)
    code = p.change(update_kernels=True)
    check(code == 0 and "The kernels are up to date" in p.text, "a second time there is nothing to do", p.text)
    p.list = copy.deepcopy(LIST)
    p.publish()
    code = p.change(update_kernels=True)
    check(code == 0 and p.kernel("nano5") == "1.10.0", "an older list does not take a kernel back", p.text)

    # A server with another interface. This build's program has the old one, so package.json has to say it
    newer = p.home / PACKAGE.name
    shutil.copytree(PACKAGE, newer)
    for file in (newer / "package.json", newer / "bin/kernels/fake-full/package.json"):
        file.write_text(json.dumps({**json.loads(file.read_text()), "interface": 2}))
    seal(newer)
    p.package = newer
    code = p.install(unattended=True)
    check(code == 0 and "The kernel nano5 1.10.0 does not fit this server" in p.text and "kernels" in p.text.lower().split("cannot be used until")[1]
          and p.kernel("nano5") == "1.10.0" and (p.root / "settings.json").read_bytes() == before, "a kernel that does not fit a new server is told, and stays with its settings", p.text)
    p.list = copy.deepcopy(NEWER)
    for k in p.list["kernels"]:
        k["releases"][0]["interface"] = 2
    p.put_archive("nano5", with_package(Hub.files["/kernels/" + release(NEWER, "nano5")[1]["url"].rsplit("/", 1)[1]], "nano5", interface=2))
    code = p.change(update_kernels=True)
    check(code == 0 and "does not fit" not in p.text and json.loads((p.root / "bin/kernels/nano5/package.json").read_text())["interface"] == 2,
          "when there is a version for the new server it is fetched", p.text)


def default_kernel():
    """A server whose own kernel has a newer version on the list"""
    p = Place("default kernel", SHELL)
    own = copy.deepcopy(LIST)
    own["default"] = "nano5"
    p.package = make_server("with-nano5", TEMP / "build", own)
    check(p.install(unattended=True) == 0 and p.kernel("nano5") == "1.2.3" and not p.loads("kernels.json"), "a first installation has the package's", p.text)
    p.list = copy.deepcopy(NEWER)
    p.publish()
    code = p.install(unattended=True)
    check(code == 0 and p.kernel("nano5") == "1.10.0", "an update brings the list's, when that is newer", p.text)
    code = p.install(unattended=True, env={"NIBBLER_KERNEL_LIST": None})
    check(code == 0 and p.kernel("nano5") == "1.10.0" and "stays at version 1.10.0" in p.text, "and never puts the package's older one in its place", p.text)


def without_kernel():
    """A package for a platform the default kernel is not made for"""
    p = Place("without kernel")
    own = copy.deepcopy(LIST)
    r = release(own, "qwen4")[0]
    other = "linux-x64" if PLATFORM != "linux-x64" else "win-arm64"
    r["packages"], r["model"]["platforms"], own["default"] = {other: r["packages"][PLATFORM]}, [other], "qwen4"
    p.package = make_server("without", make_build("bare", {}), own)
    code = p.install(unattended=True)
    check(code == 0 and "No model is installed yet" in p.text and p.kernels() == [], "it installs the server alone", p.text)
    code = p.change(models="fake-full")
    check(code == 0 and p.kernels() == ["fake-full"] and p.model("fake-full"), "and takes its kernels from the list", p.text)
    code = p.change(remove_kernel="fake-full")
    check(code == 0 and p.kernels() == [] and p.settings["models"] == [] and p.settings["defaultModel"] == "", "of which none belongs to the server", p.text)


def removing():
    p = Place("removing", SHELL)
    mine = put_part(p.home / "mine", "cascade3")
    drafter = put_part(p.home / "drafter", "qwen4", 1)
    code = p.install(models="fake-full,nano5,cascade3,qwen4", model_dir=[f"cascade3={mine}", f"qwen4/drafter={drafter}"], default_model="nano5", port=18434)
    check(code == 0 and p.kernels() == ["cascade3", "fake-full", "nano5", "qwen4"], "four models", p.text)
    s = p.settings
    s["port"], s["defaultModel"] = 0, "fake-full"
    (p.root / "settings.json").write_text(json.dumps(s))
    # A kernel of the user's own that names files of another model
    (p.root / "bin/kernels/test").mkdir()
    shutil.copy2(BIN / "table_test" / "test" / LIBRARY, p.root / "bin/kernels/test" / LIBRARY)
    shared = copy.deepcopy(MODELS["nano5"]["parts"][0])
    shared["files"].append({**shared["files"][0], "name": "../../settings.json"})
    (p.root / "bin/kernels/test/model.json").write_text(json.dumps(model_json("test", {}, shared)))
    code = p.change(remove_kernel="fake-full")
    check(code == 1 and "belongs to the server" in p.text, "the default kernel cannot be removed", p.text)
    code = p.change(remove_kernel="../kernels/nano5")
    check(code == 1 and "There is no kernel" in p.text, "nor one that is not there", p.text)
    code = p.change(remove_kernel="nano5", models="qwen4")
    check(code == 1 and "cannot be used together" in p.text, "nor together with something new", p.text)
    before = listing(p.root)
    code = p.change(remove_kernel="cascade3,qwen4", remove_models=True, dry_run=True)
    check(code == 0 and "Remove the kernel qwen4" in p.text and listing(p.root) == before, "a dry run removes nothing", p.text)
    check(p.run(p.root / "start-nibbler") == 0, "the server runs", p.text)
    try:
        old = p.port()
        code = p.change(remove_kernel="cascade3", no_start=None)
        check(code == 0 and p.kernels() == ["fake-full", "nano5", "qwen4", "test"] and not p.model("cascade3") and mine.is_dir() and str(mine) in p.text
              and "has stopped" in p.text and p.port() != old and p.ask("/v1/models")[0] == 200, "a kernel goes with its model, whose files stay; the server starts again", p.text)
    finally:
        p.run(p.root / "stop-nibbler", force=True)
    code = p.change(remove_kernel="qwen4", answers="n\ny\n")
    check(code == 0 and (p.root / "models/qwen4-nvfp4/a.bin").is_file() and "stay in" in p.text and "qwen4" not in p.kernels(), "the question about its files can be answered with no", p.text)
    code = p.change(default_model="nano5")
    check(code == 0 and p.settings["defaultModel"] == "nano5" and "no plain name" in p.text, "an installed kernel with a model.json that cannot be used is in nobody's way", p.text)
    code = p.change(remove_kernel="nano5", remove_models=True)
    check(code == 0 and p.settings["defaultModel"] == "fake-full" and (p.root / "models/mistral-5-nano/b.bin").is_file() and not p.model("nano5"),
          "files another kernel names stay, and another model is the default", (p.text, p.settings))
    code = p.change(remove_kernel="test", remove_models=True)
    check(code == 0 and not (p.root / "models/mistral-5-nano").exists() and (p.root / "settings.json").is_file() and (p.root / "models/full/data.bin").is_file(),
          "with the last one they go, and nothing else", p.text)
    code = p.run(p.root / "uninstall", unattended=True, remove_models=True)
    check(code == 0 and not p.root.exists() and drafter.is_dir(), "the uninstaller finds the files of a kernel that is gone", (p.text, [str(f) for f in p.root.rglob("*")]))


def questions():
    p = Place("questions")
    code = p.install(answers="9\n1\n\nn\ny\n")   # the server's own kernel is the first, those of the list follow
    check(code == 0 and "The models this server can run" in p.text and p.kernels() == ["fake-full"] and p.model("fake-full")["options"] == {"slots": 2, "shout": True}
          and (p.root / "models/full/data.bin").is_file(), "by hand it asks for the models and their parts", p.text)
    code = p.install(answers="")
    check(code == 0 and "Which ones" not in p.text, "an update asks nothing", p.text)
    mine = put_part(p.home / "mine", "cascade3")
    code = p.change(answers=f"4\n{mine}\nn\ny\n")
    check(code == 0 and p.model("cascade3")["dir"] == path_of(mine) and re.search(r"1  Model of fake-full.*\(installed\)", p.text), "a folder can be given as the answer", p.text)
    p.list = copy.deepcopy(NEWER)
    p.publish()
    shutil.copytree(BIN / "install_test" / "nano5-1.2.3", p.root / "bin/kernels/nano5")
    code = p.change(answers="0\ny\n")
    check(code == 0 and p.kernel("nano5") == "1.10.0", "the question comes with an update of the kernels", p.text)
    code = p.change(port=18435, answers="y\n")
    check(code == 0 and "Which ones" not in p.text and p.settings["port"] == 18435, "who asks for something else is not asked about models", p.text)


def write_earlier(p, name, settings=None, age=0):
    """An earlier installation, last used so many hours ago"""
    names = {"qwen4": "Nibbler" if WINDOWS else "nibbler", "nano5": "Nibbler-Mistral", "cascade3": "Nibbler-Cascade"}
    at = p.earlier / names[name]
    (at / "bin").mkdir(parents=True)
    (at / "bin" / EXE).write_text("not run")
    (at / "logs").mkdir()
    if settings is not None:
        (at / "settings.json").write_text(json.dumps(settings), encoding="utf-8-sig")
        os.utime(at / "settings.json", (time.time() - 1e6,) * 2)
    (at / "logs" / "nibbler-1.log").write_text("")
    os.utime(at / "logs" / "nibbler-1.log", (time.time() - 3600 * age,) * 2)
    return at


def from_qwen():
    p = Place("from qwen")
    model = put_part(p.home / "Qwen", "qwen4")
    at = write_earlier(p, "qwen4", {
        "port": 18085, "ctx": 262144, "slots": "4", "listen": "0.0.0.0", "apiKey": "a secret", "modelDir": str(model), "w4File": "", "w4": True,
        "kvGib": 0, "promptChunk": 0, "promptK8Min": -1, "agentSliceMs": 600, "promptSliceMs": 0, "blockVerify": True, "ultra": False, "ultraAccept": "3,0.1",
        "ngramBits": 4, "ngramCacheMib": 2048, "images": False, "kvDiskDir": str(p.home / "old store"), "thinkingLoop": 0, "imageFetch": False,
        "trustedOrigins": ["http://pages.example"], "alias": "my-model", "copyWide": 0, "snapshots": None, "kv8": "often"})
    put_part(at / "models" / "dflash2", "qwen4", 1)
    put_part(at / "models" / "w4", "qwen4", 2)
    before, n = listing(p.earlier), len(p.loads())
    code = p.install(unattended=True)
    text = p.text
    check(code == 0 and "a secret" not in text and listing(p.earlier) == before and len(p.loads()) == n, "the earlier installation is only read, its key is not shown", text)
    s = p.settings
    check({k: s.get(k) for k in s if k != "models"} == {
        "port": 18085, "store": path_of(p.root / "store"), "defaultModel": "my-model", "host": "0.0.0.0", "apiKey": "a secret",
        "trustedOrigins": ["http://pages.example"], "imageFetch": False, "thinkingLoop": 0}, "what concerns the server goes to the top", s)
    check(s["models"] == [{"name": "my-model", "dir": path_of(model), "kernel": "qwen4", "options": {
        "context": 262144, "kvDiskGib": 8, "slots": 4, "agentSliceMs": 600, "ultra": False, "w4": True, "ngramBits": "4", "vision": False, "copyWide": "off",
        "drafter": path_of(at / "models/dflash2"), "w4File": path_of(at / "models/w4/dense.bin")}}], "what concerns the model becomes its options", s["models"])
    for key, why in {"blockVerify": "there is no option", "ultraAccept": "no effect without ultra", "ngramCacheMib": "no effect without ngramSsd",
                     "kv8": "does not fit", "kvDiskDir": "stay behind"}.items():
        check(re.search(f"not taken over: {key}\\b.*{why}|{key}: .*{why}", text), f"{key} is reported: {why}", text)
    check("cannot be loaded" not in text, "the server can use the settings", text)
    # The user changes his mind here, and the old file no longer counts
    s["port"] = 18999
    (p.root / "settings.json").write_text(json.dumps(s))
    check(p.install(unattended=True) == 0 and p.settings == s, "it is converted once", p.text)


def from_mistral():
    p = Place("from mistral", SHELL)
    at = write_earlier(p, "nano5", {
        "port": 18086, "ctx": 131072, "slots": 4, "listen": "127.0.0.1", "headScreen": False, "copyWide": True, "trunk4": True, "promptA8": 2,
        "ultra": True, "mtpSample": False, "ctxStrict": True, "snapStride": 4096, "vision": True, "buildInfo": "x"})
    side = put_part(at / "models" / "trunk4", "nano5", 1)
    code = p.install(unattended=True)
    check(code == 0 and "do not say where the model's files are" in p.text and "-dir nano5=" in p.text.lower().replace("modeldir", "model-dir")
          and not (p.root / "settings.json").exists(), "without the model's folder it says how to go on", p.text)
    model = put_part(p.home / "Mistral", "nano5")
    code = p.install(model_dir=[f"nano5={model}"], unattended=True)
    s = p.settings
    o = s["models"][0]["options"]
    check(code == 0 and s["port"] == 18086 and s["models"][0]["dir"] == path_of(model), "with it the settings are taken over", (p.text, s))
    check(o == {"context": 131072, "slots": 4, "trunk8": True, "headScreen": 0, "copyWide": "128", "promptT4x2": True, "router8": True, "mtpAuto": True,
                "mtpSample": False, "promptGdpc": True, "promptDsa8": True, "kvPool": True, "trunk4": "gdp,dsa,dense,shared,mtp", "promptA8": "2",
                "contextStrict": True, "snapStride": 4096, "vision": True}, "switches that were one word are the options they meant", o)
    check("not taken over: buildInfo" in p.text and "not taken over: ultra" not in p.text and side.is_dir(), "what has no option is reported", p.text)


def from_cascade():
    p = Place("from cascade")
    at = write_earlier(p, "cascade3")   # one that was never changed has no settings.json
    put_part(at / "models" / "cascade-3", "cascade3")
    code = p.install(unattended=True, port=18087)
    check(code == 0 and p.settings["port"] == 18087 and p.model("cascade3") == {"name": "cascade3", "dir": path_of(at / "models/cascade-3"), "kernel": "cascade3"},
          "an installation without settings is found by its program", (p.text, p.settings))


def from_all():
    p = Place("from all", SHELL)
    qwen = write_earlier(p, "qwen4", {"port": 18085, "ctx": 65536, "w4": False}, age=5)
    put_part(qwen / "models" / "qwen4-nvfp4", "qwen4")
    nano = write_earlier(p, "nano5", {"port": 18086, "apiKey": "its secret"}, age=9)
    put_part(nano / "models" / "mistral-5-nano", "nano5")
    drafter = put_part(p.home / "drafter", "cascade3", 1)
    cascade = write_earlier(p, "cascade3", {"port": 18088, "drafter": True, "drafterDir": str(drafter), "copyDrafts": False, "copyWide": True, "prompt4bit": True}, age=1)
    put_part(cascade / "models" / "cascade-3", "cascade3")
    code = p.install(unattended=True, dry_run=True)
    check(code == 0 and not p.root.exists() and p.text.count("Take over the settings") == 3, "a dry run names all three", p.text)
    code = p.install(unattended=True)
    s = p.settings
    check(code == 0 and {m["name"] for m in s["models"]} == {"qwen4", "nano5", "cascade3"} and s["defaultModel"] == "cascade3" and s["port"] == 18088,
          "all three become models, and the one used last is the default and gives the port", (p.text, s))
    check(p.model("cascade3")["options"] == {"drafter": path_of(drafter), "copy": False, "prompt4bit": True}, "a drafter that was on stays", p.model("cascade3"))
    check(p.model("qwen4")["options"] == {"context": 65536, "w4": False, "drafter": path_of(p.root / "models/dflash2")}
          and (p.root / "models/dflash2/d.bin").is_file(), "a part that is missing and needed is downloaded", p.model("qwen4"))
    check("apiKey" not in s and "its secret" not in p.text and "Nemotron" not in p.text.split("not taken over from")[1].split("\n")[0]
          and re.search(r"not taken over from .*Mistral.*: apiKey \(one server has one\)", p.text) and re.search(r"Qwen.*: port 18085", p.text),
          "settings of which there can be one are reported", p.text)


def from_later():
    """Earlier installations whose kernels cannot be had at the time"""
    p = Place("from later", SHELL)
    qwen = write_earlier(p, "qwen4", {"port": 18085, "ctx": 65536})
    nano = write_earlier(p, "nano5", {"port": 18086})
    cascade = write_earlier(p, "cascade3")
    put_part(qwen / "models" / "qwen4-nvfp4", "qwen4"), put_part(nano / "models" / "mistral-5-nano", "nano5"), put_part(cascade / "models" / "cascade-3", "cascade3")
    Hub.faults[f"/{p.name}/kernels/" + release(LIST, "qwen4")[1]["url"].rsplit("/", 1)[1]] = ["garble"]
    p.list["kernels"] = [k for k in p.list["kernels"] if k["name"] != "nano5"]
    p.publish()
    code = p.install(unattended=True)
    check(code == 0 and p.kernels() == ["cascade3", "fake-full"] and [m["name"] for m in p.settings["models"]] == ["cascade3"], "what can be had is taken over", p.text)
    check(re.search(r"arrived damaged.* not taken over now\. Later this does it: .*install\S* -+[Mm]odels qwen4", p.text), "for the rest there is the command for later", p.text)
    check(re.search(r"Mistral.* are not taken over: there is no kernel", p.text), "or the reason", p.text)
    code = p.change(models="qwen4")
    check(code == 0 and p.model("qwen4")["options"]["context"] == 65536 and p.kernel("qwen4") == "1.2.3", "which works", p.text)


def put_in_place(p, settings, **package):
    """An earlier installation in the folder this server goes to, with its program running where that is asked for"""
    p.root.mkdir()
    for name in ["models.json", "LICENSE", "INSTALL.txt", "package.json", *(["banner.ps1", "nibbler.ico", "Start Nibbler.cmd", "Stop Nibbler.cmd", "Uninstall Nibbler.cmd",
                 "start-nibbler.ps1", "stop-nibbler.ps1", "uninstall.ps1"] if WINDOWS else ["start-nibbler.sh", "stop-nibbler.sh", "uninstall.sh"])]:
        (p.root / name).write_text("{}" if name.endswith(".json") else "of before")
    (p.root / "package.json").write_text(json.dumps({"name": "Nibbler", "version": "0.4.16", "commit": "abc", "bin": [EXE], **package}))
    (p.root / "settings.json").write_text(json.dumps(settings), encoding="utf-8-sig")
    (p.root / "bin").mkdir()
    (p.root / "bin" / "some.dll").write_text("of before")
    shutil.copy2(BIN / EXE, p.root / "bin" / EXE)
    (p.root / "logs").mkdir()


def links(p, made):
    """Windows: shortcuts as an earlier installer made them: {place/name: (target, arguments)}"""
    lines = ["$s = New-Object -ComObject WScript.Shell"]
    for name, (target, arguments) in made.items():
        path = p.home / "menu" / f"{name}.lnk"
        path.parent.mkdir(parents=True, exist_ok=True)
        lines.append(f"$l = $s.CreateShortcut('{path}'); $l.TargetPath = '{target}'; $l.Arguments = '{arguments}'; $l.WorkingDirectory = '{p.root}'; $l.Save()")
    script = p.home / "links.ps1"
    script.write_text("\n".join(lines), encoding="utf-8-sig")
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)], check=True, capture_output=True, timeout=60)


def link(p, name):
    script = p.home / "read.ps1"
    script.write_text(f"[Console]::OutputEncoding = [Text.Encoding]::UTF8; $l = (New-Object -ComObject WScript.Shell).CreateShortcut('{p.home / 'menu' / name}.lnk'); \"$($l.TargetPath) $($l.Arguments)\"",
                      encoding="utf-8-sig")
    return subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)], capture_output=True, encoding="utf-8", timeout=60).stdout.strip()


def in_place():
    """The server takes the place of the earlier one in the same folder"""
    p = Place("in place")
    put_in_place(p, {"port": 18440, "ctx": 65536, "slots": 4, "listen": "127.0.0.1", "apiKey": "a secret", "w4": True, "kvDiskDir": str(p.root / "kv-disk")})
    for part, folder in enumerate(("qwen4-nvfp4", "dflash2", "w4")):
        put_part(p.root / "models" / folder, "qwen4", part)
    (p.root / "kv-disk").mkdir()
    (p.root / "kv-disk" / "c.bin").write_text("a conversation")
    if WINDOWS:
        shell = os.path.expandvars(r"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe")
        links(p, {"Programs/Nibbler/Start Nibbler": (p.root / "Start Nibbler.cmd", ""), "Programs/Nibbler/Uninstall Nibbler": (p.root / "Uninstall Nibbler.cmd", ""),
                  "Desktop/Start Nibbler": (p.root / "Start Nibbler.cmd", ""), "Startup/Start Nibbler": (shell, f'-File "{p.root / "start-nibbler.ps1"}" -Minimized')})
    before = listing(p.root)
    code = p.install(unattended=True, dry_run=True)
    check(code == 0 and "Updating Nibbler 0.4.16 to" in p.text and "Take over the settings" in p.text and listing(p.root) == before, "a dry run says it is an update and changes nothing", p.text)
    # Its program runs
    running = subprocess.Popen([p.root / "bin" / EXE, "--model", ROOT / "kernels/fake/model", "--kernels", BIN / "kernels", "--port", "18440", "--api-key", "a secret"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    n = len(p.loads())
    code = p.install(unattended=True, no_start=None)
    text = p.text
    check("The server has stopped." in text and running.poll() is not None, "the running server is stopped", text)
    running.kill()
    s = p.settings
    check(s["port"] == 18440 and s["apiKey"] == "a secret" and s["host"] == "127.0.0.1" and s["defaultModel"] == "qwen4" and "a secret" not in text, "its port and key stay", (text, s))
    folder = lambda name: path_of(p.root / "models" / name)
    o = s["models"][0]["options"]
    check(len(s["models"]) == 1 and s["models"][0]["dir"] == folder("qwen4-nvfp4") and o["context"] == 65536 and o["slots"] == 4 and o["drafter"] == folder("dflash2")
          and o["w4File"] == folder("w4/dense.bin"), "its settings are the model's options, with the files where they are", s)
    check(len(p.loads()) == n and "checking qwen4-nvfp4/a.bin" in text, "the model files are checked and not downloaded", text)
    kept = json.loads((p.root / "settings.earlier.json").read_text(encoding="utf-8-sig"))
    check(kept["ctx"] == 65536 and "settings.earlier.json" in text and "0.4.16" in text, "the settings of before are kept", text)
    gone = ["models.json", "bin/some.dll", *(["banner.ps1", "nibbler.ico", "Start Nibbler.cmd"] if WINDOWS else [])]
    check(not [g for g in gone if (p.root / g).exists()] and "of before" not in (p.root / "LICENSE").read_text() and (p.root / "kv-disk" / "c.bin").is_file(),
          "its program files are gone, what the user has stays")
    check(code == 0 and p.ask("/v1/models", key="a secret")[0] == 200 and p.port() == 18440, "the new server runs on its port", text)
    if WINDOWS:
        check(menu_of(p) == ["Nibbler Dashboard.url", "Start Nibbler.lnk", "Stop Nibbler.lnk", "Uninstall Nibbler.lnk"] and "start-nibbler.cmd" in link(p, "Programs/Nibbler/Start Nibbler"),
              "the Start menu leads to it", (menu_of(p), link(p, "Programs/Nibbler/Start Nibbler")))
        check("start-nibbler.cmd" in link(p, "Desktop/Start Nibbler") and "start-nibbler.ps1" in link(p, "Startup/Start Nibbler") and "-Minimized" not in link(p, "Startup/Start Nibbler"),
              "so do the desktop and the start at sign-in", link(p, "Startup/Start Nibbler"))
    s["port"] = 18441
    (p.root / "settings.json").write_text(json.dumps(s))
    code = p.install(unattended=True)
    check(code == 0 and p.settings == s and "It has taken the place" not in p.text, "the next update is one like any other", p.text)
    p.run(p.root / "stop-nibbler")
    code = p.run(p.root / "uninstall", unattended=True)
    left = sorted(f.relative_to(p.root).as_posix() for f in p.root.rglob("*") if f.is_file() and "models" not in f.parts)
    check(code == 0 and left == ["kv-disk/c.bin"] and not menu_of(p) and not menu_of(p, "Desktop") and not menu_of(p, "Startup"), "the uninstaller finds all of it", (p.text, left))


def in_place_refused():
    p = Place("in place refused", SHELL)
    put_in_place(p, {"port": 18442, "modelDir": str(p.home / "gone")})
    before = listing(p.root)
    code = p.install(unattended=True)
    check(code == 1 and "is left as it is" in p.text and listing(p.root) == before, "without its model's files the earlier server stays as it is", p.text)
    code = p.run(p.package / "install", root=p.root, remove_kernel="qwen4", unattended=True)
    check(code == 1 and "holds no installation" in p.text, "it has no kernels to remove", p.text)
    code = p.install(unattended=True, no_convert=True)
    check(code == 0 and not (p.root / "settings.json").exists() and (p.root / "settings.earlier.json").is_file(), "without the settings it can be replaced", p.text)
    model = put_part(p.home / "Qwen", "qwen4")
    code = p.install(unattended=True, model_dir=f"qwen4={model}")
    check(code == 0 and p.settings["port"] == 18442 and p.model("qwen4")["dir"] == path_of(model), "and they are taken over later, when its model is asked for", p.text)
    other = Place("in place other", SHELL)
    put_in_place(other, {"port": 1}, name="Another program")
    code = other.install(unattended=True)
    check(code == 1 and "holds another program (Another program)" in other.text, "another program's folder is refused", other.text)


def in_place_unmarked():
    """An earlier installation without the files that say what it is, or with this server's program over it already"""
    for name, gone, over, models in (("no package.json", ["package.json"], False, None), ("nor models.json", ["package.json", "models.json"], False, None),
                                     ("a package over it", ["package.json", "models.json"], True, None), ("an install that kept its settings", ["package.json", "models.json"], True, [])):
        p = Place(f"in place, {name}", SHELL)
        model = put_part(p.home / "Qwen", "qwen4")
        old = {"port": 18444, "ctx": 65536, "listen": "127.0.0.1", "w4": False, "modelDir": str(model), **({} if models is None else {"models": models})}
        put_in_place(p, old)
        for g in gone:
            (p.root / g).unlink()
        if over:
            shutil.copytree(p.package, p.root, dirs_exist_ok=True)
        before = listing(p.root)
        install = p.change if over else p.install
        code = install(unattended=True, dry_run=True)
        check(code == 0 and "Take over the settings" in p.text and listing(p.root) == before, f"{name}: a dry run finds the settings and changes nothing", p.text)
        code = install(unattended=True)
        s = p.settings
        kept = p.root / "settings.earlier.json"
        check(code == 0 and s["port"] == 18444 and s["models"][0]["dir"] == path_of(model) and s["models"][0]["options"]["context"] == 65536 and not {"ctx", "listen", "w4"} & set(s),
              f"{name}: its settings are taken over", (p.text, s))
        check(kept.is_file() and json.loads(kept.read_text(encoding="utf-8-sig"))["ctx"] == 65536 and "are kept in settings.earlier.json" in p.text and (p.root / "bin" / EXE).is_file()
              and "there is no setting" not in p.text and "of version ." not in p.text, f"{name}: they are kept, and the server reads the new ones", p.text)
        code = install(unattended=True)
        check(code == 0 and p.settings == s, f"{name}: the next run changes nothing", p.text)
    p = Place("in place, ours", SHELL)
    p.install(unattended=True)
    (p.root / "settings.json").write_text(json.dumps({"port": 18445, "models": []}))
    code = p.install(unattended=True)
    check(code == 0 and p.settings == {"port": 18445, "models": []} and not (p.root / "settings.earlier.json").exists(), "this server's settings without a model stay as they are", p.text)


def in_place_service():
    """Linux: the service of the earlier installation"""
    for enabled in (True, False):
        p = Place(f"in place service {enabled}")
        fake_systemctl(p)
        put_in_place(p, {"port": 18443})
        put_part(p.root / "models" / "qwen4-nvfp4", "qwen4"), put_part(p.root / "models" / "dflash2", "qwen4", 1)
        unit = p.home / "config/systemd/user/nibbler.service"
        unit.parent.mkdir(parents=True)
        unit.write_text(f'# nibbler.service\n[Service]\nExecStart="{p.root}/start-nibbler.sh"\n')
        if enabled:
            (unit.parent / "default.target.wants").mkdir()
            (unit.parent / "default.target.wants" / unit.name).symlink_to(unit)
        code = p.install(unattended=True)
        if enabled:
            check(code == 0 and f'ExecStart="{p.root}/bin/nibbler"' in unit.read_text() and "enable --quiet nibbler.service" in (p.home / "told").read_text(),
                  "a service that started by itself goes on with this server", (p.text, unit.exists() and unit.read_text()))
        else:
            check(code == 0 and not unit.exists(), "one that did not is gone: the start script needs none", p.text)


def fake_systemctl(p):
    """A systemctl and a loginctl that write down what they are told"""
    (p.home / "tools").mkdir()
    for name in ("systemctl", "loginctl"):
        (p.home / "tools" / name).write_text(f'#!/bin/sh\necho "$0 $*" | sed "s/.*tools.//" >> "{p.home}/told"\n')
        (p.home / "tools" / name).chmod(0o755)
    p.env["PATH"] = f"{p.home / 'tools'}:{p.env['PATH']}"


def service():
    """Linux: the user's service, with a systemctl that writes down what it is told"""
    p = Place("service")
    put_part(p.home / "mine", "fake-full")
    fake_systemctl(p)
    code = p.install(model_dir=f"fake-full={p.home / 'mine'}", autostart=True)
    unit = p.home / "config/systemd/user/nibbler.service"
    text = unit.read_text() if unit.exists() else ""
    check(code == 0 and f'ExecStart="{p.root}/bin/nibbler" --settings "{p.root}/settings.json"' in text and "enable-linger" in p.text, "a service is made", (p.text, text))
    check("enable --quiet nibbler.service" in (p.home / "told").read_text(), "and enabled")
    if shutil.which("systemd-analyze"):
        r = subprocess.run(["systemd-analyze", "--user", "verify", str(unit)], capture_output=True, text=True)
        check(r.returncode == 0 and "nibbler.service" not in r.stderr, "systemd accepts it", r.stderr)
    code = p.install(no_autostart=True)
    check(code == 0 and not unit.exists() and "disable --quiet" in (p.home / "told").read_text(), "and removed again", p.text)


GROUPS = [package, fresh, again, update, downloads, folders, refusals, adding, fetching, lists, fitting, cards, readers, updating, default_kernel, without_kernel, removing,
          questions, from_qwen, from_mistral, from_cascade, from_all, from_later, in_place, in_place_refused, in_place_unmarked]
if not WINDOWS:
    GROUPS += [service, in_place_service]
if sys.argv[2:]:
    GROUPS = [g for g in GROUPS if g.__name__ in sys.argv[2:]]

results, took = {}, {}


def run_group(g):
    group.lines, group.failed = [], 0
    start = time.time()
    try:
        g()
    except Exception:
        check(False, f"{g.__name__} came to its end", traceback.format_exc() + "\nThe last output:\n" + group.place.text)
    results[g.__name__], took[g.__name__] = (group.lines, group.failed), time.time() - start


hub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
threading.Thread(target=hub.serve_forever, daemon=True).start()
try:
    BUILD, LIST, NEWER = make_kernels()
    PACKAGE = make_server("package", BUILD, LIST)
    PLATFORM = json.loads((PACKAGE / "package.json").read_text())["platform"]
    threads = [threading.Thread(target=run_group, args=(g,)) for g in GROUPS]
    [t.start() for t in threads], [t.join() for t in threads]
finally:
    hub.shutdown()
    shutil.rmtree(TEMP, ignore_errors=True)
for g in GROUPS:
    print(f"-- {g.__name__} ({took[g.__name__]:.0f} s)")
    print("\n".join(results[g.__name__][0]))
failed = sum(f for _, f in results.values())
print(f"{failed} checks FAILED" if failed else "all checks passed")
sys.exit(1 if failed else 0)
