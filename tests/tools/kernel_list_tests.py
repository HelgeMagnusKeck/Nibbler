"""kernel_list_tests.py - tools/kernel_list.py: whether this repository's kernels.json is well-formed, how releases are
added to a list and replaced in it, and which lists and archives it refuses. Nothing is downloaded.

usage: python tests/tools/kernel_list_tests.py
"""
import copy, hashlib, io, json, pathlib, subprocess, sys, tarfile, tempfile, zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import kernel_list

failed = 0


def check(ok, what, got=None):
    global failed
    print(("ok      " if ok else "FAILED  ") + what + ("" if ok or got is None else f"\n        got: {str(got)[-1500:]}"))
    failed += not ok


def model(name, **changes):
    return {"format": 1, "kernel": name, "title": name, "about": "A model.", "license": {"name": "L", "url": "https://l.example"}, "gpus": ["nvidia:12.1"],
            "platforms": list(kernel_list.PLATFORMS), "memory": {"gpu_gib": 1, "ram_gib": 1}, "options": {}, "parts": [], **changes}


def archive(folder, name, version, platform, interface=1, **changes):
    """The archive of a kernel as far as the tool looks into it"""
    package = {"name": "nibbler-kernel", "kernel": name, "version": version, "commit": "a" * 40, "interface": interface, "platform": platform}
    files = {f"{name}/package.json": {**package, **changes.pop("package", {})}, f"{name}/model.json": model(name, **changes)}
    path = folder / f"Nibbler-Kernel-{name}-{version}-{platform}{'.zip' if platform.startswith('win') else '.tar.gz'}"
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "w") as z:
            for n, value in files.items():
                z.writestr(n, json.dumps(value))
    else:
        with tarfile.open(path, "w:gz") as t:
            for n, value in files.items():
                info, data = tarfile.TarInfo(n), json.dumps(value).encode()
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
    return path


def tool(file, *args):
    r = subprocess.run([sys.executable, "-IB", ROOT / "tools" / "kernel_list.py", "--list", file, *map(str, args)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


value = json.loads((ROOT / "kernels.json").read_text(encoding="utf-8"))
check(kernel_list.problems(value) == [], "kernels.json is well-formed", kernel_list.problems(value))
code, text = tool(ROOT / "kernels.json", "check")
check(code == 0 and value["default"] in text, "check says which kernels are on it", text)

with tempfile.TemporaryDirectory(prefix="nibbler-list-") as temp:
    temp = pathlib.Path(temp)
    file = temp / "list.json"
    read = lambda: json.loads(file.read_text())
    first = archive(temp, "one", "1.0.0", "win-arm64")
    code, text = tool(file, "add", first)
    check(code == 1 and "--repository" in text and not file.exists(), "a new kernel needs its repository", text)
    code, text = tool(file, "add", first, archive(temp, "one", "1.0.0", "linux-x64"), "--repository", "https://k.example/one.git/")
    k = read()["kernels"][0]
    p = k["releases"][0]["packages"]
    check(code == 0 and read()["default"] == "one" and k["repository"] == "https://k.example/one" and list(p) == ["win-arm64", "linux-x64"], "the first kernel makes a list", text)
    check(p["win-arm64"] == {"url": f"https://k.example/one/releases/download/v1.0.0/{first.name}", "size": first.stat().st_size,
                             "sha256": hashlib.sha256(first.read_bytes()).hexdigest()}, "with address, size and checksum of each archive", p)
    check("win-x64" in text, "and a word about the platforms that are missing", text)
    tool(file, "add", archive(temp, "two", "0.9.0", "linux-arm64"), "--repository", "https://k.example/two", "--url", "http://127.0.0.1:1/x/")
    check([k["name"] for k in read()["kernels"]] == ["one", "two"] and read()["default"] == "one"
          and read()["kernels"][1]["releases"][0]["packages"]["linux-arm64"]["url"].startswith("http://127.0.0.1:1/x/Nibbler-Kernel-two"), "a second one follows it", read())
    tool(file, "add", archive(temp, "one", "1.2.0", "win-arm64"))
    versions = lambda: [(r["version"], r["interface"]) for r in read()["kernels"][0]["releases"]]
    check(versions() == [("1.2.0", 1)], "a release takes the place of the one for the same interface", versions())
    tool(file, "add", archive(temp, "one", "2.0.0", "win-arm64", interface=2))
    check(versions() == [("2.0.0", 2), ("1.2.0", 1)], "one for another interface stands before it", versions())
    tool(file, "add", archive(temp, "one", "1.10.0", "win-arm64"))
    check(versions() == [("2.0.0", 2), ("1.10.0", 1)], "the newest interface stays the first", versions())

    good = read()
    before = file.read_bytes()
    for what, archives in {
        "archives of two versions": [archive(temp, "one", "3.0.0", "win-arm64", 3), archive(temp, "one", "3.0.1", "linux-x64", 3)],
        "archives with different model.json": [archive(temp, "one", "3.1.0", "win-arm64", 3), archive(temp, "one", "3.1.0", "linux-x64", 3, title="another")],
        "a release without a commit": [archive(temp, "one", "3.2.0", "win-arm64", 3, package={"commit": ""})],
        "a model.json of another kernel": [archive(temp, "two", "0.9.1", "linux-arm64", kernel="one")],
        "an archive for a platform its model.json does not name": [archive(temp, "one", "3.3.0", "win-arm64", 3, platforms=["linux-x64"])],
    }.items():
        code, text = tool(file, "add", *archives)
        check(code == 1 and file.read_bytes() == before and "Traceback" not in text, f"refused: {what}", text)

    def change(at, value):
        """The good list with one thing changed: at is the way to it"""
        out = copy.deepcopy(good)
        place = out
        for step in at[:-1]:
            place = place[step]
        place[at[-1]] = value
        return out
    r = ("kernels", 0, "releases", 0)
    package = (*r, "packages", "win-arm64")
    for what, at, bad in [
        ("another format", ("format",), 2), ("no kernels", ("kernels",), {}), ("a default that is not there", ("default",), "none"),
        ("a name with a path in it", ("kernels", 0, "name"), "../one"), ("a name twice", ("kernels", 0, "name"), "two"),
        ("no address of the repository", ("kernels", 0, "repository"), "k.example"), ("no release", ("kernels", 0, "releases"), []),
        ("a version that is none", (*r, "version"), "2.0"), ("an interface that is none", (*r, "interface"), "2"),
        ("the same interface twice", (*r, "interface"), 1), ("an abbreviated commit", (*r, "commit"), "abc1234"), ("another kernel's model.json", (*r, "model"), model("two")),
        ("no package", (*r, "packages"), {}), ("an unknown platform", (*r, "packages", "mac-arm64"), good["kernels"][0]["releases"][0]["packages"]["win-arm64"]),
        ("an address without encryption", (*package, "url"), "http://k.example/x.zip"), ("an address that only looks like this computer's", (*package, "url"), "http://localhost.example/x"),
        ("a size of zero", (*package, "size"), 0), ("half a checksum", (*package, "sha256"), "ab" * 16)]:
        wrong = change(at, bad)
        check(kernel_list.problems(wrong), f"a list is refused: {what}")
    memory = {"gpu_gib": 1, "ram_gib": 1}
    for what, cards in [("without a maker", {"gpus": ["12.1"]}), ("in capitals", {"gpus": ["NVIDIA:12.1"]}), ("without an architecture", {"gpus": ["amd:"]}),
                        ("that is no text", {"gpus": [12.1]}), ("outside a list", {"gpus": "nvidia:12.1"}), ("of a part, without a maker", {"parts": [{"gpus": ["gfx1151"]}]}),
                        ("with memory that gpus does not name", {"memory_on": {"amd:gfx1151": memory}})]:
        wrong = change((*r, "model"), model("one", **cards))
        check(len(kernel_list.problems(wrong)) == 1, f"a list is refused: a graphics card {what}", kernel_list.problems(wrong))
    without = model("one")
    del without["gpus"]
    for what, right in [("cards of two makers", model("one", gpus=["nvidia:8.9", "amd:gfx90a"], memory_on={"amd:gfx90a": memory}, parts=[{"gpus": ["amd:gfx90a"]}])),
                        ("no card", without), ("an empty list of cards", model("one", gpus=[]))]:
        check(kernel_list.problems(change((*r, "model"), right)) == [], f"a list is good: {what}", kernel_list.problems(change((*r, "model"), right)))
    file.write_text(json.dumps(change(("default",), "none")))
    code, text = tool(file, "check")
    check(code == 1 and "not on the list" in text, "check ends with 1 then", text)

print(f"{failed} checks FAILED" if failed else "all checks passed")
sys.exit(1 if failed else 0)
