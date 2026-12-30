"""install_build.py - builds the server with its default kernel from this source, packs it and runs the package's installer:
a new installation, or an update of the one that is there, with its settings and models. After a `git pull` this is all
there is to do.

usage: python tools/install_build.py [<options of the installer>...]
  the options are those of install.cmd or install.sh, for example -Models none or --autostart

The kernel is brought to the commit the server was tested with. The build is build/main, as of `build.cmd main`.
"""
import os, pathlib, subprocess, sys, tarfile, zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kernel_list


def run(*command, **options):
    if code := subprocess.run([str(c) for c in command], cwd=ROOT, **options).returncode:
        sys.exit(code)


def main():
    windows = os.name == "nt"
    kernel = kernel_list.read(ROOT / "kernels.json")["default"]
    run(sys.executable, "-B", ROOT / "tools" / "get_kernels.py", kernel)
    # A folder of Windows seen from WSL is slow to build in, so build.sh has another place for it
    seen = str(ROOT).startswith("/mnt/")
    builds = pathlib.Path(os.environ.get("NIBBLER_BUILD_ROOT") or (pathlib.Path.home() / "nibbler-build" / ROOT.name if seen else ROOT / "build"))
    run(*(["cmd", "/c", ROOT / "build.cmd"] if windows else [ROOT / "build.sh"]), "main", f"kernels={kernel}")

    out = builds / "main" / "package"
    for old in out.glob("Nibbler-*") if out.is_dir() else []:
        if old.is_file():
            old.unlink()
    # For this computer only, so its paths may be in it
    run(sys.executable, "-B", ROOT / "tools" / "package.py", builds / "main" / "bin", "--out", out, "--private-ok")
    archive = next(f for f in out.iterdir() if f.name.endswith((".zip", ".tar.gz")))
    top = out / archive.name.removesuffix(".zip").removesuffix(".tar.gz")
    if windows:
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)
        run("cmd", "/c", top / "install.cmd", *sys.argv[1:], env={**os.environ, "NIBBLER_NO_PAUSE": "1"})
    else:
        with tarfile.open(archive) as t:
            t.extractall(out, filter="tar")
        run(top / "install.sh", *sys.argv[1:])


if __name__ == "__main__":
    main()
