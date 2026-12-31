"""text_rules.py - what code, comments and documents of this repository must keep to: the server knows no model, comments
tell what holds now and not what was, public headers explain every declaration, links lead somewhere.

usage: python tests/text_rules.py [<repository>]   (this one; a kernel's repository can be checked too)
"""
import pathlib, re, subprocess, sys

ROOT = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1]
SERVER = (ROOT / "server").is_dir()
CODE = {".h", ".cpp", ".cu", ".cuh", ".py", ".cmake", ".cmd", ".sh", ".html", ".js"}
listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True).stdout.split("\n")
if not any(listed):   # a copy without Git
    listed = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.parts[len(ROOT.parts)] not in ("build", ".git")]
FILES = [f for f in listed if f and (ROOT / f).is_file() and not f.startswith("third_party/") and f != "tests/text_rules.py"]
failed = 0


def report(what, found):
    global failed
    print(f"{'FAILED ' if found else 'ok     '} {what}")
    for line in found[:40]:
        print("        " + line)
    failed += bool(found)


def lines(accept):
    for f in FILES:
        if accept(pathlib.PurePosixPath(f)):
            for n, line in enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").split("\n"), 1):
                yield f, n, line


def search(pattern, accept):
    p = re.compile(pattern)
    return [f"{f}:{n}: {line.strip()[:140]}" for f, n, line in lines(accept) if p.search(line)]


text = lambda f: f.suffix in CODE | {".md"} or f.name == "CMakeLists.txt"
product = lambda f: f.suffix in CODE and f.parts[0] in ("server", "sdk")
comment = re.compile(r"(?://|#|\*|<!--|\"\"\"|^\s*rem )(.*)")

if SERVER:
    report("server/ and sdk/ name no model, no vocabulary and no marker of one",
           search(r"(?i)qwen|nemochonk|mistral|cascade|deepseek|248[,_']?320|<\|im_|<tool_call>|</think>", product))
report("no computer, user or private address", search(r"(?i)[a-z]:[\\/]+users[\\/]+(?!you|name|%)|/home/(?!you)[a-z]+/|\b192\.168\.\d+\.\d+:\d",
              lambda f: text(f) and f.parts[:2] != ("tests", "json")))
history = re.compile(r"(?i)\blevers?\b|\bpr-[a-z0-9]+|\b(?:since|before|until) (?:version |v)?\d+\.\d+\.\d+|\bused to\b (?!\w+ing)|"
                     r"\b20\d\d-\d\d-\d\d\b|\bformerly\b|\bpreviously\b|\bold server\b")
found = []
for f, n, line in lines(text):
    if f.startswith("tests/") and not f.endswith(".md"):
        continue   # dates and versions are data there
    said = line if f.endswith(".md") else " ".join(m.group(1) for m in [comment.search(line)] if m)
    if history.search(said):
        found.append(f"{f}:{n}: {line.strip()[:140]}")
report("no history: dates, numbers of tasks, branches, earlier versions", found)

# Every type, function and constant at the outer level of a public header has a comment above it or behind it, alone or
# with the group it stands in (up to the next empty line).
found = []
declares = re.compile(r"^(?:template .*|struct|class|enum|inline|constexpr|using|typedef|#define NI|[A-Za-z_][A-Za-z_:<>*& ]*\()")
for f in FILES if SERVER else []:
    if not (f.startswith("sdk/") and f.endswith((".h", ".cuh"))):
        continue
    block, begins = [], 1
    for n, line in enumerate((ROOT / f).read_text(encoding="utf-8").split("\n") + [""], 1):
        if line.strip():
            block.append(line)
            continue
        if any(declares.match(l) for l in block) and not any("//" in l or "/*" in l for l in block):
            if not all(re.match(r"^(?:struct|class) \w+;$|^#|^namespace|^}|^using namespace|^static_assert|^inline .*::\w+\(|^    |^$", l) for l in block):
                found.append(f"{f}:{begins}: {block[0].strip()[:120]}")
        block, begins = [], n + 1
report("every declaration of the public headers is explained", found)

found = []
for f, n, line in lines(lambda f: f.suffix == ".md"):
    for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", line):
        if "://" not in target and not (ROOT / f).parent.joinpath(target).exists():
            found.append(f"{f}:{n}: {target}")
report("no dead link in the documents", found)
for f in ("README.md", "LICENSE", *(["AGENTS.md"] if (ROOT / ".not-public").exists() else [])):   # a public copy has no AGENTS.md
    report(f"there is a {f}", [] if (ROOT / f).is_file() else [f])
sys.exit(1 if failed else 0)
