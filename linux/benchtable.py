# Tables of the Linux runs (linux/bench.sh output) against the repo's 2026-12-17 / 2026-12-10 numbers (BENCHMARKS.md,
# README.md), as Markdown. Usage: python3 -I linux/benchtable.py <bench dir>
import csv, glob, json, os, statistics as st, sys

B = sys.argv[1]
REPO_WRITE = {  # Nibbler 0.4.2 speed options, 2026-12-17 (BENCHMARKS.md)
    "C++ new code": 224, "C# new code": 257, "JS new code": 254, "C++ rewrite file": 1249, "C# rewrite file": 563,
    "JS rewrite file": 603, "C++ code edit": 575, "C# code edit": 543, "JS code edit": 560, "C++ write tests": 235,
    "C# write tests": 287, "JS write tests": 289, "C++ think, then code": 176, "C# think, then code": 174,
    "JS think, then code": 182}
REPO_DEF = {  # defaults, 2026-12-10 (README table)
    "C++ new code": 232, "C# new code": 257, "JS new code": 254, "C++ rewrite file": 832, "C# rewrite file": 520,
    "JS rewrite file": 559, "C++ code edit": 544, "C# code edit": 520, "JS code edit": 530, "C++ write tests": 236,
    "C# write tests": 299, "JS write tests": 311, "C++ think, then code": 185, "C# think, then code": 184,
    "JS think, then code": 191}
REPO_READ = {4: 7688, 8: 8020, 16: 8047, 32: 7867, 64: 7783, 128: 7247, 192: 6618, 256: 6242, 512: 5875, 1024: 5093}
REPO_READ_DEF = {4: 6070, 32: 6232, 128: 5826}
REPO_AT = {1: 262, 2: 419, 4: 466, 8: 572}
REPO_AT_DEF = {1: 256, 2: 344, 4: 451, 8: 589}
REPO_PROSE = {"Short story": 139, "Essay": 139, "Explain": 146, "Letter": 160, "Rewrite prose": 334, "Translate": 128}


def load(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(B, pattern))):
        out.append(json.load(open(f)))
    return out


def by_name(runs):
    d = {}
    for run in runs:
        for t in run:
            d.setdefault(t["name"], []).append(t)
    return d


def fmt(x, nd=0):
    return "-" if x is None else f"{x:,.{nd}f}"


def ratio(a, b):
    return "-" if not a or not b else f"{a / b:.2f}"


def write_table(pattern, repo, title):
    runs = load(pattern)
    if not runs: return
    d = by_name(runs)
    print(f"\n### {title} ({len(runs)} runs)\n")
    print("| Test | Repo | Ours, run 1 / 2 | Ours, mean | Ratio | Drafts taken (ours) | Tokens |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    means, repos = [], []
    for name, rep in repo.items():
        ts = d.get(name, [])
        sp = [t["write"] for t in ts if t.get("write")]
        m = st.mean(sp) if sp else None
        acc = [r["accepted"] / r["drafted"] for t in ts for r in t["runs"] if r.get("drafted")]
        tok = " / ".join(str(t["tokens"]) for t in ts)
        print(f"| {name} | {rep:,} | {' / '.join(fmt(x, 1) for x in sp)} | {fmt(m, 1)} | {ratio(m, rep)} | "
              f"{fmt(100 * st.mean(acc)) + ' %' if acc else '-'} | {tok} |")
        if m: means.append(m), repos.append(rep)
    per_run = []
    for run in runs:
        w = [t["write"] for t in run if t["name"] in repo and t.get("write")]
        if len(w) == len(repo): per_run.append(st.mean(w))
    rm = st.mean(repo.values())
    om = st.mean(means) if means else None
    print(f"| **Mean of the 15** | **{rm:,.1f}** | {' / '.join(fmt(x, 1) for x in per_run)} | **{fmt(om, 1)}** | "
          f"**{ratio(om, rm)}** | | |")
    # all tokens over writing time
    for i, run in enumerate(runs):
        toks = sum(r["tokens"] for t in run if t["name"] in repo for r in t["runs"])
        secs = sum(r["tokens"] / r["write"] for t in run if t["name"] in repo for r in t["runs"] if r.get("write"))
        print(f"\nRun {i + 1}: all {toks:,} tokens over {secs:.1f} s of writing = {toks / secs:.0f} tok/s"
              + (" (repo: 255)" if repo is REPO_WRITE else ""), end="")
    print()


def read_table(pattern, repo, title):
    runs = load(pattern)
    if not runs: return
    d = by_name(runs)
    print(f"\n### {title} ({len(runs)} runs)\n")
    print("| Prompt | Repo | Ours, run 1 / 2 | Ours, mean | Ratio | Prompt tokens |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for k, rep in repo.items():
        name = f"Read {k if k < 1024 else 1}{'K' if k < 1024 else 'M'} tokens of code"
        ts = d.get(name, [])
        sp = [t["read"] for t in ts if t.get("read")]
        m = st.mean(sp) if sp else None
        print(f"| {k if k < 1024 else '1M'}{'K' if k < 1024 else ''} | {rep:,} | {' / '.join(fmt(x) for x in sp)} | "
              f"{fmt(m)} | {ratio(m, rep)} | {ts[0]['prompt'] if ts else '-'} |")


def atonce_table(pattern, repo, title):
    runs = load(pattern)
    if not runs: return
    d = by_name(runs)
    print(f"\n### {title} ({len(runs)} runs)\n")
    print("| Requests at once | Repo (all together) | Ours, run 1 / 2 | Ours, mean | Ratio | Ours, each (server timings) | Drafts taken |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for n, rep in repo.items():
        ts = d.get(f"{n} at once", [])
        sp = [t["together"] for t in ts if t.get("together")]
        m = st.mean(sp) if sp else None
        each = [t["write"] for t in ts]
        acc = [r["accepted"] / r["drafted"] for t in ts for r in t["runs"] if r.get("drafted")]
        print(f"| {n} | {rep:,} | {' / '.join(fmt(x) for x in sp)} | {fmt(m)} | {ratio(m, rep)} | "
              f"{' / '.join(fmt(x) for x in each)} | {fmt(100 * st.mean(acc)) + ' %' if acc else '-'} |")


def prose_table():
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(B, "prose-*.json")))]
    if not runs: return
    print(f"\n### Prose, tools/prosebench.py ({len(runs)} runs)\n")
    print("| Test | Repo (mean of 2) | Ours, run 1 / 2 | Ours, mean | Ratio | Drafts taken (ours) | Tokens | Hit limit |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    ms = []
    for name, rep in REPO_PROSE.items():
        rs = [r for run in runs for r in run["results"] if r["task"] == name]
        sp = [r["tok_s"] for r in rs]
        m = st.mean(sp)
        ms.append(m)
        print(f"| {name} | {rep} | {' / '.join(fmt(x, 1) for x in sp)} | {fmt(m, 1)} | {ratio(m, rep)} | "
              f"{' / '.join(str(round(100 * r['draft_accept'])) + ' %' for r in rs)} | "
              f"{' / '.join(str(r['tokens']) for r in rs)} | {' / '.join('yes' if r['hit_limit'] else 'no' for r in rs)} |")
    rm = st.mean(REPO_PROSE.values())
    print(f"| **Mean of the 6** | **{rm:.1f}** | | **{st.mean(ms):.1f}** | **{ratio(st.mean(ms), rm)}** | | | |")


def gpu_table():
    print("\n### GPU clocks and power under load (nvidia-smi every 1 s, samples with utilization >= 50 %)\n")
    print("| Run | Samples | SM clock median (min-max), MHz | Power median (max), W | Temp max, °C |")
    print("| --- | ---: | --- | --- | ---: |")
    for f in sorted(glob.glob(os.path.join(B, "*.gpu.csv"))):
        rows = []
        for r in csv.reader(open(f)):
            try:
                rows.append((float(r[1].split()[0]), float(r[3].split()[0]), float(r[4]), float(r[5].split()[0])))
            except (ValueError, IndexError):
                pass
        busy = [r for r in rows if r[3] >= 50]
        if not busy: continue
        c = [r[0] for r in busy]; p = [r[1] for r in busy]
        print(f"| {os.path.basename(f)[:-8]} | {len(busy)} | {st.median(c):.0f} ({min(c):.0f}-{max(c):.0f}) | "
              f"{st.median(p):.1f} ({max(p):.1f}) | {max(r[2] for r in busy):.0f} |")


write_table("write-*.json", REPO_WRITE, "Writing, the 15 tests: speed options (128K, 4 slots, wide copy 128, Key16, 8-bit prompt path)")
read_table("read-*.json", REPO_READ, "Prefill: speed options (1M, kv8, every prompt on the 8-bit path with all options)")
atonce_table("atonce-*.json", REPO_AT, "Requests at once (prefill settings, 8 slots)")
prose_table()
write_table("defaults-*.json", REPO_DEF, "Writing, server defaults (192K, 8 slots)")
read_table("defaults-*.json", REPO_READ_DEF, "Prefill, server defaults")
atonce_table("defaults-*.json", REPO_AT_DEF, "Requests at once, server defaults")
gpu_table()
