"""get_kernels.py - clones kernels of the list (kernels.json) into kernels/, where the build finds them.

usage: python tools/get_kernels.py [<kernel>... | all] [--latest]
  without a name it is the list's default kernel; the build does this by itself when kernels/ has only the examples
  --latest    the newest commit of the kernel's main branch, instead of the one the server was tested with

A clone that is there already is brought to that commit, unless it has changes of its own. A copy of this repository on
another host than the list names takes the kernels from beside itself there: a mirror is complete without the original.
"""
import argparse, pathlib, re, subprocess, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kernel_list

ROOT = kernel_list.ROOT


def git(*args, at=ROOT, need=True):
    r = subprocess.run(["git", "-C", str(at), *args], stdout=subprocess.PIPE, text=True)
    if need and r.returncode:
        sys.exit(f"get_kernels.py: git {' '.join(args)} failed")
    return r.stdout.strip()


def host(address):
    # One letter before the colon is a drive of Windows
    m = re.match(r"\w+://(?:[^@/]*@)?([^/:]+)|(?:[^@/]*@)?([^/:]{2,}):", address)
    return (m[1] or m[2] or "").lower() if m else ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kernels", nargs="*")
    p.add_argument("--latest", action="store_true")
    a = p.parse_args()
    everything = kernel_list.read(ROOT / "kernels.json")
    listed = {k["name"]: k for k in everything["kernels"]}
    names = list(listed) if a.kernels == ["all"] else a.kernels or [everything["default"]]
    if unknown := [n for n in names if n not in listed]:
        sys.exit(f"get_kernels.py: {', '.join(unknown)} is not on the list, which has {', '.join(listed)}")
    origin = git("config", "--get", "remote.origin.url", need=False)
    for name in names:
        source = listed[name]["repository"]
        if host(origin) and host(origin) != host(source):
            source = origin.rstrip("/").rsplit("/", 1)[0] + "/" + source.rsplit("/", 1)[1] + ".git"
        to = ROOT / "kernels" / name
        if not to.exists():
            git("clone", "-q", source, str(to))
        elif not (to / ".git").exists():
            sys.exit(f"get_kernels.py: {to} is there and is no clone")
        elif git("status", "--porcelain", at=to):
            print(f"{name}: has changes of its own and stays as it is")
            continue
        else:
            git("fetch", "-q", "origin", at=to)
        if a.latest:
            git("switch", "-q", "main", at=to)
            git("merge", "-q", "--ff-only", "origin/main", at=to)
        else:
            git("checkout", "-q", "--detach", listed[name]["releases"][0]["commit"], at=to)
        print(f"{name}: {git('log', '-1', '--format=%h %s', at=to)}")


if __name__ == "__main__":
    main()
