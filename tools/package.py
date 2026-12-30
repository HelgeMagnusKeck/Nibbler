"""package.py - makes the archives people install from out of a finished build: the server's, with the default kernel, the
installer of the build's system, the list of kernels and SHA256SUMS; or, with --kernel, that of one kernel. It checks
what it packs and what it packed.

usage: python tools/package.py <folder with the programs> [--kernel <name>]... [--out <folder>] [--list <file>] [--private-ok]
  the folder      build/main/bin on Windows, ~/nibbler-build/.../bin on Linux; a build for other computers is made with
                  NIBBLER_CMAKE_ARGS=-DNIBBLER_RELEASE=ON (build.cmd, build.sh)
  --kernel        packs this kernel of the build and not the server; more than once for several, "all" for all with a
                  model.json
  --out           where the archives go (dist, in this repository)
  --list          the list of kernels, instead of kernels.json: for tests
  --private-ok    paths of this computer in the programs and changes without a commit in a kernel are reported and do not
                  stop it: never for an archive others get

Nibbler-<version>-<platform>.zip or Nibbler-Kernel-<name>-<version>-<platform>.zip (.tar.gz for Linux) appears,
and beside it its checksum. The system and the processor are those of the build, and it must be able to run here.
docs/installation.md and docs/kernels.md show what is in the archives.
"""
import argparse, getpass, hashlib, json, pathlib, re, shutil, struct, subprocess, sys, tarfile, tempfile, zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kernel_list

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLAIN = re.compile(r"(?!\.+$)[A-Za-z0-9._-]+")
# What a program may ask of the system. The C and C++ runtimes are linked in, and so is what a kernel needs of its GPU
# maker's toolkit: nothing has to be installed first. The libraries of a GPU's driver are loaded at run time.
WINDOWS_DLLS = set("""kernel32 user32 advapi32 shell32 ole32 oleaut32 ws2_32 winhttp bcrypt ntdll psapi pdh dbghelp gdi32
                      setupapi cfgmgr32 iphlpapi shlwapi version powrprof avrt winmm crypt32 normaliz rpcrt4 userenv dxgi""".split())
LINUX_LIBRARIES = re.compile(r"(libc|libm|libdl|libpthread|librt|libresolv|libutil)\.so\.\d+|ld-linux-[\w-]+\.so\.\d|"
                             r"libcurl\.so\.4")
GLIBC = (2, 39)   # Ubuntu 24.04's and DGX OS 7's


def die(text):
    print("package.py: " + text, file=sys.stderr)
    sys.exit(1)


def text_at(data, at):
    return data[at:data.index(b"\0", at)].decode("ascii", "replace")


def read_pe(data):
    """Platform and imported DLLs of a Windows program."""
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    machine, sections = struct.unpack_from("<HH", data, pe + 4)
    optional = pe + 24
    table = optional + struct.unpack_from("<H", data, pe + 20)[0]
    ranges = [struct.unpack_from("<IIII", data, table + 40 * i + 8) for i in range(sections)]

    def place(rva):
        for size, address, raw_size, raw in ranges:
            if address <= rva < address + max(size, raw_size):
                return rva - address + raw
        die("a program's import table is broken")
    dlls = []
    for directory, entry, name in ((1, 20, 12), (13, 32, 4)):   # imports, and those loaded at first use
        rva = struct.unpack_from("<I", data, optional + 112 + 8 * directory)[0]
        at = place(rva) if rva else 0
        while rva and (n := struct.unpack_from("<I", data, at + name)[0]):
            dlls.append(text_at(data, place(n)))
            at += entry
    return {0xAA64: "win-arm64", 0x8664: "win-x64"}.get(machine), dlls


def read_elf(data):
    """Platform, needed libraries, own search paths and the glibc versions a Linux program asks for."""
    machine = struct.unpack_from("<H", data, 18)[0]
    at, size, count = struct.unpack_from("<Q", data, 40)[0], *struct.unpack_from("<HH", data, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, at + size * i) for i in range(count)]
    needed, paths, glibc = [], [], []
    for _, kind, _, _, offset, length, link, info, _, _ in sections:
        names = sections[link][4] if link < count else 0
        if kind == 6:   # the dynamic section
            for i in range(offset, offset + length, 16):
                tag, value = struct.unpack_from("<QQ", data, i)
                if tag == 1:
                    needed.append(text_at(data, names + value))
                elif tag in (15, 29):
                    paths.append(text_at(data, names + value))
        elif kind == 0x6FFFFFFE:   # the versions it needs of each library
            while info:
                _, entries, _, aux, following = struct.unpack_from("<HHIII", data, offset)
                a = offset + aux
                for _ in range(entries):
                    _, _, _, name, step = struct.unpack_from("<IHHII", data, a)
                    if m := re.fullmatch(r"GLIBC_(\d+)\.(\d+)(?:\.\d+)?", text_at(data, names + name)):
                        glibc.append((int(m[1]), int(m[2])))
                    a += step
                offset += following
                info -= 1
    return {183: "linux-arm64", 62: "linux-x64"}.get(machine), needed, paths, max(glibc, default=(0, 0))


def check_program(path, private, private_ok):
    """Looks at a program or kernel file and returns its platform."""
    data = path.read_bytes()
    if data[:2] == b"MZ":
        platform, dlls = read_pe(data)
        for dll in dlls:
            stem = dll.lower().removesuffix(".dll").removesuffix(".drv")
            if stem not in WINDOWS_DLLS and not stem.startswith(("api-ms-win-", "ext-ms-")):
                die(f"{path} needs {dll}, which is neither Windows' own nor in the package")
    elif data[:4] == b"\x7fELF":
        platform, needed, paths, glibc = read_elf(data)
        for library in needed:
            if not LINUX_LIBRARIES.fullmatch(library):
                die(f"{path} needs {library}, which not every system has")
        if paths:
            die(f"{path} looks for libraries in {', '.join(paths)}, a folder of this computer")
        if glibc > GLIBC:
            die(f"{path} needs glibc {glibc[0]}.{glibc[1]}; {GLIBC[0]}.{GLIBC[1]} is what the supported systems have")
    else:
        die(f"{path} is no program")
    if not platform:
        die(f"{path} is for a processor this server is not made for")
    low = data.lower()
    for word in private:
        for form in (word.encode(), word.encode("utf-16-le")):
            if (at := low.find(form)) >= 0:
                if not private_ok:
                    die(f"{path} holds a path of this computer: {data[max(0, at - 20):at + 100]!r}. Build it with "
                        "NIBBLER_CMAKE_ARGS=-DNIBBLER_RELEASE=ON")
                print(f"  note: {path.name} holds a path of this computer")
                return platform
    return platform


def private_words():
    """What must not be in a package: this computer's folders and its user, in every way they are written."""
    user = getpass.getuser().lower()
    words = {f"users\\{user}", f"users/{user}", f"users\\\\{user}", f"/home/{user}"}
    for folder in (pathlib.Path.home(), ROOT):
        words |= {str(folder).lower(), folder.as_posix().lower()}
    mail = subprocess.run(["git", "-C", str(ROOT), "config", "user.email"], capture_output=True, text=True).stdout
    return {w for w in words | {mail.strip().lower()} if len(w) > 5}


def temporary_folder():
    """Windows can hold a program for a moment after it ended: that must not stop a finished package."""
    return tempfile.TemporaryDirectory(prefix="nibbler-package-", ignore_cleanup_errors=True)


def ask(exe, *args):
    r = subprocess.run([str(exe), *map(str, args)], capture_output=True, encoding="utf-8", timeout=60)
    if r.returncode:
        die(f"{exe} {' '.join(map(str, args))} ended with exit code {r.returncode}: {r.stderr.strip()}")
    return r.stdout


def check_model(path, kernel, platform):
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("format") != 1 or m.get("kernel") != kernel:
        die(f"{path}: format is not 1, or it is not about the kernel {kernel}")
    if platform not in m["platforms"]:
        die(f"{path} does not name {platform}, for which the kernel is built")
    for key in ("title", "about", "license", "memory", "options", "parts"):
        if key not in m:
            die(f"{path} has no {key}")
    if wrong := kernel_list.gpu_problem(m):
        die(f"{path}: {wrong}")
    if sum(not p["option"] for p in m["parts"]) != 1 or m["parts"][0]["option"]:
        die(f"{path}: the first part, and only this one, must be the model's folder (option \"\")")
    for part in m["parts"]:
        names = [part["folder"], *([part["file"]] if part["file"] else [])]
        if part["file"] and part["file"] not in [f["name"] for f in part["files"]]:
            die(f"{path}: {part['file']} is not among the files of its part")
        for f in part["files"]:
            names += f["name"].split("/")
            if not re.fullmatch("[0-9a-f]{64}", f["sha256"]) or f["size"] <= 0 or not re.fullmatch("[0-9a-f]{40}", f["commit"]):
                die(f"{path}: size, sha256 or commit of {f['name']} is not one")
        for name in names:
            if not PLAIN.fullmatch(name):
                die(f"{path}: '{name}' is no plain name")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def commit_of(folder, reported, private_ok):
    """The whole commit of a kernel's repository, which must be what the kernel file says it was built from."""
    source = ROOT / "kernels" / folder
    if not (source / ".git").exists():
        return reported
    git = lambda *a: subprocess.run(["git", "-C", str(source), *a], capture_output=True, text=True).stdout.strip()
    head = git("rev-parse", "HEAD")
    problem = ("has changes without a commit" if git("status", "--porcelain")
               else f"is at {head[:7]}, and the kernel was built from {reported or 'no commit'}" if not reported or not head.startswith(reported) else "")
    if problem and not private_ok:
        die(f"{source} {problem}: commit and build again, so that others can build the same")
    if problem:
        print(f"  note: {source} {problem}")
    return head


def find_kernels(built, exe, library):
    """The kernels of a build, by their own names: {name: (folder, version, commit)}."""
    found = {}
    for folder in sorted(built.iterdir()) if built.is_dir() else []:
        if (folder / library).is_file() and (folder / "model.json").is_file():
            with temporary_folder() as temp:   # alone, so that it is known whose name it is
                alone = pathlib.Path(temp) / folder.name
                alone.mkdir()
                shutil.copyfile(folder / library, alone / library)
                described = json.loads(ask(exe, "--kernels", temp, "--describe"))["kernels"]
            if len(described) != 1 or not PLAIN.fullmatch(described[0]["name"]):
                die(f"the server does not accept {folder / library}")
            found[described[0]["name"]] = folder, described[0]["version"], described[0]["commit"]
    return found


def put_kernel(to, name, kernel, library, platform, interface, a, private):
    """Makes the folder a kernel has in its archive and in an installation. docs/kernels.md"""
    folder, version, commit = kernel
    if check_program(folder / library, private, a.private_ok) != platform:
        die(f"{folder / library} is not for {platform}")
    check_model(folder / "model.json", name, platform)
    to.mkdir(parents=True)
    for file in (library, "model.json", "NOTICES.md"):
        if (folder / file).is_file():
            shutil.copyfile(folder / file, to / file)
    source = ROOT / "kernels" / folder.name / "LICENSE"
    if source.is_file():
        shutil.copyfile(source, to / "LICENSE")
    elif not a.private_ok:
        die(f"{source} is missing: an archive says under which license it is")
    write_json(to / "package.json", {"name": "nibbler-kernel", "kernel": name, "version": version,
                                     "commit": commit_of(folder.name, commit, a.private_ok), "interface": interface, "platform": platform})


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def pack(top, out, windows, private):
    """Makes the archive of a folder with the folder's name in it and compares what comes out again. Returns the archive."""
    files = sorted(f for f in top.rglob("*") if f.is_file())
    for f in files:
        if f.suffix in (".dll", ".so", ".exe") or f.parent.name == "bin":
            continue
        text = f.read_bytes().replace(b"\r\n", b"\n")
        if f.suffix in (".ps1", ".cmd", ".sh", ".txt") and not text.isascii():
            die(f"{f.name} is not plain ASCII")   # Windows PowerShell 5.1 would read it wrongly
        for word in private:
            if word.encode() in text.lower():
                die(f"{f.name} holds '{word}'")
        if windows and f.suffix in (".ps1", ".cmd", ".txt"):
            text = text.replace(b"\n", b"\r\n")
        f.write_bytes(text)
    sums = {f.relative_to(top.parent).as_posix(): sha256(f) for f in files}
    if (top / "installer").is_dir():   # the installer looks at the package before it copies it
        lines = "".join(f"{s}  {n.split('/', 1)[1]}\n" for n, s in sums.items())
        (top / "SHA256SUMS").write_text(lines, newline="\n")
        files.append(top / "SHA256SUMS")

    out.parent.mkdir(parents=True, exist_ok=True)
    archive = out.with_name(out.name + (".zip" if windows else ".tar.gz"))
    if windows:
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, f.relative_to(top.parent).as_posix())
    else:
        def plain(info):   # no name and no rights of this computer
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            info.mode = 0o755 if info.isdir() or info.name.endswith((".sh", "/bin/nibbler")) else 0o644
            return info
        with tarfile.open(archive, "w:gz") as t:
            t.add(top, top.name, filter=plain)

    there = top.parent / "unpacked"   # as somebody who downloads it finds it
    if windows:
        with zipfile.ZipFile(archive) as z:
            z.extractall(there)
    else:
        with tarfile.open(archive) as t:
            t.extractall(there, filter="tar")
    for name, digest in sums.items():
        if sha256(there / name) != digest:
            die(f"{name} is not the same in the archive")
    digest = sha256(archive)
    pathlib.Path(str(archive) + ".sha256").write_text(f"{digest}  {archive.name}\n", newline="\n")
    return archive, len(files), digest


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bin", type=pathlib.Path)
    p.add_argument("--kernel", action="append", default=[])
    p.add_argument("--out", type=pathlib.Path, default=ROOT / "dist")
    p.add_argument("--list", type=pathlib.Path, default=ROOT / "kernels.json")
    p.add_argument("--private-ok", action="store_true")
    a = p.parse_args()
    exe = next((e for e in (a.bin / "nibbler.exe", a.bin / "nibbler") if e.is_file()), None)
    if not exe:
        die(f"there is no server in {a.bin}")
    private = private_words()
    platform = check_program(exe, private, a.private_ok)
    windows = platform.startswith("win-")
    library = "kernel.dll" if windows else "kernel.so"
    says = re.match(r"nibbler (\d+\.\d+\.\d+) \(kernel interface (\d+)\)", ask(exe, "--version"))
    if not says:
        die("nibbler --version does not begin with its version and that of the kernel interface")
    version, interface = says[1], int(says[2])
    built = find_kernels(a.bin / "kernels", exe, library)

    for name in list(built) if "all" in a.kernel else a.kernel:
        if name not in built:
            die(f"there is no kernel {name} with a model.json in {a.bin / 'kernels'}. There is: {', '.join(built) or 'none'}")
        with temporary_folder() as temp:
            top = pathlib.Path(temp) / name
            put_kernel(top, name, built[name], library, platform, interface, a, private)
            archive, count, digest = pack(top, a.out / f"Nibbler-Kernel-{name}-{built[name][1]}-{platform}", windows, private)
            if [k["name"] for k in json.loads(ask(exe, "--kernels", top.parent / "unpacked", "--describe"))["kernels"]] != [name]:
                die("the server does not find the kernel in its archive")
        print(f"{archive}: {archive.stat().st_size / 1e6:.1f} MB, {count} files\nsha256 {digest}")
    if a.kernel:
        return

    listed = kernel_list.read(a.list)
    default = listed["default"]
    made_for = {p for k in listed["kernels"] if k["name"] == default for r in k["releases"] for p in r["model"]["platforms"]}
    if default not in built and (platform in made_for or not made_for):
        die(f"{default}, the default kernel, is not in {a.bin / 'kernels'} (tools/get_kernels.py {default})")
    kernels = [default] if default in built else []
    with temporary_folder() as temp:
        top = pathlib.Path(temp) / f"Nibbler-{version}-{platform}"
        (top / "bin" / "kernels").mkdir(parents=True)
        shutil.copyfile(exe, top / "bin" / exe.name)
        for name in kernels:
            put_kernel(top / "bin" / "kernels" / name, name, built[name], library, platform, interface, a, private)
        (top / "installer").mkdir()
        for source in sorted((ROOT / "installer" / ("windows" if windows else "linux")).iterdir()):
            if not source.is_file():
                continue
            shared = source.stem in ("common", "gpus", "kernels") or source.suffix == ".py"   # what no user starts
            shutil.copyfile(source, top / ("installer" if shared else ".") / source.name)
        shutil.copyfile(ROOT / "installer" / "earlier-settings.json", top / "installer" / "earlier-settings.json")
        shutil.copyfile(ROOT / "installer" / "THIRD-PARTY-NOTICES.md", top / "THIRD-PARTY-NOTICES.md")
        shutil.copyfile(ROOT / "LICENSE", top / "LICENSE")
        shutil.copyfile(a.list, top / "kernels.json")
        write_json(top / "package.json", {"name": "nibbler", "version": version, "interface": interface, "platform": platform,
                                          "kernels": [{"name": n, "version": built[n][1]} for n in kernels]})
        archive, count, digest = pack(top, a.out / top.name, windows, private)
        packed = top.parent / "unpacked" / top.name / "bin" / exe.name
        if ask(packed, "--version").split()[1] != version:
            die("the packed server is another version")
        if [k["name"] for k in json.loads(ask(packed, "--describe"))["kernels"]] != kernels:
            die("the packed server does not find the packed kernel")
    print(f"{archive}: {archive.stat().st_size / 1e6:.1f} MB, {count} files, kernel: "
          + (", ".join(f"{n} {built[n][1]}" for n in kernels) or f"none, {default} is not made for {platform}"))
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
