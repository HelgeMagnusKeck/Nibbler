# numbered_replay.py - lever 10 (docs/LEVERS.md): an agent's edit and rewrite of a file its read tool showed with line
# numbers. Each case asks once for the file back (a whole rewrite with one name changed, or one region of it changed),
# from a prompt that shows the file in one of the read tools' formats (cat -n "     1\t", "     1→", "1: ", "   1 | ")
# or as is, greedy and sampled; it prints the drafts offered and kept, the tokens per round (NIBBLER_TRACE's request
# lines) and the speed as a by-product. It starts nibbler on port 8096 (never 8085), runs, and stops it.
# GPU: run it through tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 600 <basalt>\.venv\Scripts\python.exe -Is tools\numbered_replay.py
#        build\<name>\bin\nibbler.exe [quick]
# quick: only the cat -n and as-is cases. REPLAY_ARGS: nibbler's arguments (an environment variable, since gpu.ps1 would
# take arguments that start with - for its own); default "--model-dir D:\Models\nvidia-Qwen4-35B-NVFP4 --ctx 65536
# --slots 8".
# The file is src/engine/policy.cpp as of master 7ba1965 (read with git show, so later edits do not change the case).
# Lever 10b: app=<Nibbler-App folder> replays the app benchmark's "Files with line numbers" cases instead (the C++
# sample include/search/text_index.h read from the app's BenchmarkSamples.cpp, its prompts as tools/appbench.py builds
# them, the server's default sampling with seed 42, as the app sends them; greedy as well). only=<text>: only the
# cases whose name holds it. rounds=<folder>: one file per case with every round (rows offered, tokens written, the
# text it wrote; NIBBLER_TRACE's rows and the reply's logprobs tokens). REPLAY_PORT: the port (default 8096).
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
PORT = int(os.environ.get("REPLAY_PORT", "8096"))
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_ARGS = r"--model-dir D:\Models\nvidia-Qwen4-35B-NVFP4 --ctx 65536 --slots 8"

FORMATS = {
    "cat -n (tab)": lambda i, line: f"{i:6}\t{line}",
    "arrow": lambda i, line: f"{i:6}\u2192{line}",
    "colon": lambda i, line: f"{i}: {line}",
    "bar": lambda i, line: f"{i:4} | {line}",
}


def http(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def start(exe, extra, trace):
    env = dict(os.environ, NIBBLER_TRACE=trace)
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(PORT)] + extra, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.perf_counter()
    while True:
        if server.poll() is not None:
            raise SystemExit("nibbler exited")
        try:
            if http("/health", timeout=1)[0] == 200:
                break
        except OSError:
            pass
        if time.perf_counter() - t0 > 120:
            server.kill()
            raise SystemExit("nibbler did not answer /health in 120 s")
        time.sleep(0.2)
    print(f"nibbler ready in {time.perf_counter() - t0:.1f} s ({' '.join(extra)})", flush=True)
    return server


def view(file_text, fmt):
    if fmt is None:
        return file_text + "\n"
    return "".join(FORMATS[fmt](i, line) + "\n" for i, line in enumerate(file_text.split("\n"), 1))


def app_prompt(file_text, fmt, task):
    # tools/appbench.py numbered_prompt (the app's Benchmark.cpp numberedPrompt), word for word
    bare = ", without the line numbers" if fmt else ""
    p = ("This is include/search/text_index.h as the read tool shows it" + (", with line numbers" if fmt else "")
         + ":\n\n" + view(file_text, fmt) + "\n")
    if task == "rewrite":
        return p + ("Rename `doc_lengths_` to `lengths_` everywhere in this file. Reply with the whole new file in one "
                    "```cpp block" + bare + ", and nothing else.")
    return p + ("Change only the functions `search` and `document_count`: in `search`, rename `avg_length` to "
                "`mean_length` and return an empty list at once when `limit` is 0; make `document_count` count only "
                "the documents whose length is above 0. Reply with only those two functions as changed, in one ```cpp "
                "block" + bare + ", and nothing else.")


def body(file_text, fmt, task, temperature, app=False, logprobs=False):
    if app:
        b = {"messages": [{"role": "user", "content": app_prompt(file_text, fmt, task)}], "max_tokens": 4096,
             "seed": 42, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        if temperature is not None:
            b["temperature"] = temperature
        if logprobs:
            b["logprobs"] = True
        return b
    shown = "with line numbers " if fmt else ""
    user = f"This is src/engine/policy.cpp as the read tool shows it {shown}:\n\n" + view(file_text, fmt) + "\n"
    if task == "rewrite":
        user += ("Rename `max_drafts` to `draft_cap` everywhere in this file. Reply with the whole new file in one ```cpp "
                 "block" + (", without the line numbers" if fmt else "") + ", and nothing else.")
    else:
        user += ("Rename `kOffsetWeight` to `kBlend` in the functions from `RoundCost::ms` through "
                 "`DraftCalibration::update`, and make `RoundCost::observe` also return early when `ms` is not finite "
                 "(std::isfinite). Reply with only those functions as changed, in one ```cpp block"
                 + (" without the line numbers" if fmt else "") + ", and nothing else.")
    b = {"messages": [{"role": "user", "content": user}], "max_tokens": 6000, "seed": 42,
         "temperature": temperature, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    if logprobs:
        b["logprobs"] = True
    return b


def trace_requests(path):
    # the request lines, each with the decode rounds before it: (rows, tokens) of the rows whose rows > 0
    out = []
    rounds = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("# request "):
                    w = line.split()
                    out.append({w[i]: w[i + 1] for i in range(2, len(w) - 1, 2)})
                    out[-1]["_rounds"] = rounds
                    rounds = []
                elif not line.startswith("#"):
                    w = line.split()
                    if len(w) >= 3 and int(w[1]) > 0:
                        rounds.append((int(w[1]), int(w[2])))
    except OSError:
        pass
    return out


def once(b, trace):
    seen = len(trace_requests(trace))
    st, r = http("/v1/chat/completions", b)
    t = r.get("timings", {})
    rounds = None
    per_round = []
    for _ in range(50):   # the trace is written when the batch falls idle, right after the reply
        reqs = trace_requests(trace)
        if len(reqs) > seen:
            rounds = int(reqs[-1]["rounds"])
            per_round = reqs[-1]["_rounds"]
            break
        time.sleep(0.1)
    n = t.get("predicted_n", 0)
    lp = (r["choices"][0].get("logprobs") or {}).get("content") or []
    return {"tok_s": t.get("predicted_per_second", 0.0), "n": n, "offered": t.get("draft_n", 0),
            "kept": t.get("draft_n_accepted", 0), "rounds": rounds,
            "text": r["choices"][0]["message"].get("content") or "", "per_round": per_round,
            "pieces": [e.get("token", "") for e in lp]}


def dump_rounds(path, r):
    # One line per round: its rows (drafts + 1), the tokens it wrote, and their text (escaped). The last round's end
    # token has no logprobs entry, so its text is one token short. (NIBBLER_SOURCE_TRACE tells more: the source of
    # each round's drafts and the proposal a refused copy made.)
    pieces = r["pieces"]
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# tokens {r['n']} rounds {r['rounds']} drafts kept {r['kept']} / {r['offered']}\n")
        f.write("# rows tokens refused text\n")
        k = 0
        for rows, tokens in r["per_round"]:
            text = "".join(pieces[k:k + tokens])
            k += tokens
            refused = "x" if tokens < rows else "."
            f.write(f"{rows:4} {tokens:4} {refused} {json.dumps(text, ensure_ascii=False)}\n")


def main():
    args = sys.argv[1:]
    exe = args[0]
    opts = dict(a.split("=", 1) for a in args[1:] if "=" in a)
    quick = "quick" in args[1:]
    app = opts.get("app")
    rounds_dir = opts.get("rounds")
    if rounds_dir:
        os.makedirs(rounds_dir, exist_ok=True)
    extra = os.environ.get("REPLAY_ARGS", DEFAULT_ARGS).split()
    fmts = ["cat -n (tab)", None] if quick else ["cat -n (tab)", "arrow", "colon", "bar", None]
    if app:
        import re
        src = open(os.path.join(app, "src", "server", "BenchmarkSamples.cpp"), encoding="utf-8").read()
        m = re.search(r'const char\*\s+cpp\s*\(\s*\)\s*\{\s*return\s+R"sample\((.*?)\)sample"', src, re.S)
        file_text = m.group(1).replace("\r", "")
        # in the app's order (the rewrites, then the edits) at its sampling (no temperature: the server's default),
        # then the edits greedy
        cases = [(f, task, None) for task in ("rewrite", "edit") for f in fmts]
        cases += [(f, "edit", 0.0) for f in fmts]
    else:
        file_text = subprocess.run(["git", "-C", ROOT, "show", "7ba1965:src/engine/policy.cpp"], capture_output=True,
                                   text=True, encoding="utf-8", check=True).stdout.rstrip("\n")
        cases = [(f, task, 0.0) for task in ("rewrite", "edit") for f in fmts]
        cases += [("cat -n (tab)", task, 1.0) for task in ("rewrite", "edit")] + [(None, "rewrite", 1.0)]
    def name_of(fmt, task, temp):
        return f"{task}, {fmt or 'as is'}, " + ("app sampling" if temp is None else f"T {temp:g}")
    if "only" in opts:
        cases = [c for c in cases if opts["only"] in name_of(*c)]
    trace = os.path.join(tempfile.gettempdir(), f"numbered_replay_{os.getpid()}.trace")
    server = start(exe, extra, trace)
    try:
        print(f"{'case':38} {'tokens':>6} {'rounds':>6} {'tok/round':>9} {'drafts kept / offered':>22} {'tok/s':>7}")
        for fmt, task, temp in cases:
            r = once(body(file_text, fmt, task, temp, app=bool(app), logprobs=bool(rounds_dir)), trace)
            tpr = f"{r['n'] / r['rounds']:.2f}" if r["rounds"] else "?"
            name = name_of(fmt, task, temp)
            if rounds_dir:
                fn = "".join(ch if ch.isalnum() else "_" for ch in name)
                dump_rounds(os.path.join(rounds_dir, fn + ".txt"), r)
                with open(os.path.join(rounds_dir, fn + ".reply.txt"), "w", encoding="utf-8") as f:
                    f.write(r["text"])
            print(f"{name:38} {r['n']:6} {r['rounds'] or '?':>6} {tpr:>9} {r['kept']:>10} / {r['offered']:<10} "
                  f"{r['tok_s']:7.1f}", flush=True)
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()
        try:
            os.remove(trace)
        except OSError:
            pass


if __name__ == "__main__":
    main()
