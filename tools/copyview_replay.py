# copyview_replay.py - levers 85 and 86 (docs/LEVERS.md): an agent's edit written as a diff (a unified diff, an
# apply_patch patch) and a JSON answer that quotes the file (response_format json_schema), from a prompt that shows the
# file. Prints the drafts offered and kept, the tokens per round (NIBBLER_TRACE's request lines) and the speed as a
# by-product, per server run, and whether every run wrote the same text. It starts nibbler on port 8096 (never 8085)
# once per run in modes=, runs every case, and stops it.
# GPU: run it through tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 900 <python> -Is tools\copyview_replay.py
#        build\<name>\bin\nibbler.exe [modes=off,on] [only=<text>,..] [rounds=<folder>]
# modes (comma list, default off,on): off = NIBBLER_DIFF_VIEW=0 and NIBBLER_JSON_VIEW=0 (the views off), on = the
# server as it is, emu = off plus the views sent as OpenAI's `prediction` field (the side text the views would be, to
# measure before they exist); emu:<forms> the diff views in those forms, oldest first (S ' ', M '-', P '+', X each line
# after '-' and again after '+'; emu is emu:PMS). only=<text>[,<text>..]: the cases whose name holds one of them.
# REPLAY_ARGS: nibbler's arguments (default "--ctx 65536 --slots 8": the model files from NIBBLER_MODELS and
# NIBBLER_MODEL_DIR, src/model/devdirs.h);
# REPLAY_PORT: the port (default 8096). rounds=<folder>: one file per case and run with every round (rows offered,
# tokens written, the text) and the reply.
# The file is src/engine/policy.cpp as of master 7ba1965 (git show, as tools/numbered_replay.py), 257 lines.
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
DEFAULT_ARGS = "--ctx 65536 --slots 8"
PATH = "src/engine/policy.cpp"

EDIT = ("Rename `kOffsetWeight` to `kBlend` in the functions from `RoundCost::ms` through `DraftCalibration::update` "
        "(and its definition), and make `RoundCost::observe` also return early when `ms` is not finite "
        "(std::isfinite).")
MOVE = ("Move the function `DraftCalibration::update` to the end of the file, right before the namespace's closing "
        "brace, unchanged.")
RENAME = "Rename `max_drafts` to `draft_cap` everywhere in this file."

UDIFF = (" Reply with the change as a unified diff of " + PATH + " (as `git diff` writes it: the --- and +++ lines, then "
         "hunks with 3 lines of context) in one ```diff block, and nothing else.")
PATCH = (" Reply with the change as a patch for the apply_patch tool, in one ``` block and nothing else. Its format:\n"
         "*** Begin Patch\n*** Update File: " + PATH + "\n@@ <the line of the enclosing function or block>\n"
         " <a context line, after one space>\n-<a removed line>\n+<an added line>\n*** End Patch\n"
         "Give 3 lines of context before and after each change; a new @@ line starts each change.")

FORMATS = {"cat -n": lambda i, line: f"{i:6}\t{line}"}

FILE_SCHEMA = {"type": "json_schema", "json_schema": {"name": "file", "strict": True, "schema": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
    "required": ["path", "content"], "additionalProperties": False}}}
EDITS_SCHEMA = {"type": "json_schema", "json_schema": {"name": "edits", "strict": True, "schema": {
    "type": "object", "properties": {"edits": {"type": "array", "items": {
        "type": "object", "properties": {"old_string": {"type": "string"}, "new_string": {"type": "string"}},
        "required": ["old_string", "new_string"], "additionalProperties": False}}},
    "required": ["edits"], "additionalProperties": False}}}


def http(path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def port_free():
    try:
        http("/health", timeout=2)
        return False
    except OSError:
        return True


def start(exe, extra, trace, env_extra):
    env = dict(os.environ, NIBBLER_TRACE=trace, **env_extra)
    log_path = trace + ".log"   # the server's own output, shown when it does not come up
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(PORT)] + extra, env=env, stdout=log,
                              stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    while True:
        if server.poll() is not None:
            log.close()
            with open(log_path, encoding="utf-8", errors="replace") as f:
                print("".join(f.readlines()[-20:]))
            raise SystemExit(f"nibbler exited ({server.returncode})")
        try:
            if http("/health", timeout=1)[0] == 200:
                break
        except OSError:
            pass
        if time.perf_counter() - t0 > 180:
            server.kill()
            raise SystemExit("nibbler did not answer /health in 180 s")
        time.sleep(0.2)
    print(f"nibbler ready in {time.perf_counter() - t0:.1f} s ({' '.join(extra)}; {env_extra or 'views as built'})",
          flush=True)
    return server


def stop(server):
    server.terminate()
    try:
        server.wait(10)
    except subprocess.TimeoutExpired:
        server.kill()


def view(file_text, fmt):
    if fmt is None:
        return file_text + "\n"
    return "".join(FORMATS[fmt](i, line) + "\n" for i, line in enumerate(file_text.split("\n"), 1))


def emulated(file_text, kind, forms="PMS"):
    # what the views would add as side text: the file's lines after ' ' (S), '-' (M), '+' (P), or each line after '-'
    # and again after '+' (X), in the order given (the newest last: ties go to it) (lever 85); or the file JSON-escaped
    # as a string's inside (lever 86)
    lines = (file_text + "\n").splitlines(keepends=True)
    if kind == "diff":
        one = {"S": lambda ln: " " + ln, "M": lambda ln: "-" + ln, "P": lambda ln: "+" + ln, "X": lambda ln: "-" + ln + "+" + ln}
        return "".join("".join(one[f](ln) for ln in lines) for f in forms)
    return json.dumps(file_text + "\n", ensure_ascii=False)[1:-1]


def case_body(file_text, case, temperature, emu, forms="PMS"):
    kind, fmt = case
    shown = f"This is {PATH} as the read tool shows it" + (" with line numbers" if fmt else "") + ":\n\n"
    user = shown + view(file_text, fmt) + "\n"
    b = {"max_tokens": 6000, "seed": 42, "temperature": temperature, "cache_prompt": False,
         "chat_template_kwargs": {"enable_thinking": False}}
    if kind == "udiff edit":
        user += EDIT + UDIFF
    elif kind == "udiff move":
        user += MOVE + UDIFF
    elif kind == "patch edit":
        user += EDIT + PATCH
    elif kind == "json rewrite":
        user += RENAME + " Reply with a JSON object: `path` (the file's path) and `content` (the whole new file)."
        b["response_format"] = FILE_SCHEMA
    elif kind == "json edits":
        user += (EDIT + " Reply with a JSON object whose `edits` list the changes: each `old_string` a part of the "
                 "file as it is now (whole lines, enough to be unique), `new_string` what replaces it.")
        b["response_format"] = EDITS_SCHEMA
    elif kind == "rewrite":   # the control: the file back as is, no view applies
        user += RENAME + " Reply with the whole new file in one ```cpp block, and nothing else."
    elif kind == "rewrite, diff word":   # the control with the diff views made (the prompt names a diff), unused
        user += RENAME + " Reply with the whole new file in one ```cpp block, not a diff, and nothing else."
    if emu and not kind.startswith("rewrite"):
        b["prediction"] = {"type": "content", "content": emulated(file_text, "json" if kind.startswith("json") else "diff", forms)}
    b["messages"] = [{"role": "user", "content": user}]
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
    lp = (r["choices"][0].get("logprobs") or {}).get("content") or []
    return {"tok_s": t.get("predicted_per_second", 0.0), "n": t.get("predicted_n", 0), "offered": t.get("draft_n", 0),
            "kept": t.get("draft_n_accepted", 0), "rounds": rounds,
            "text": r["choices"][0]["message"].get("content") or "", "per_round": per_round,
            "pieces": [e.get("token", "") for e in lp]}


def dump_rounds(path, r):
    pieces = r["pieces"]
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# tokens {r['n']} rounds {r['rounds']} drafts kept {r['kept']} / {r['offered']}\n")
        f.write("# rows tokens refused text\n")
        k = 0
        for rows, tokens in r["per_round"]:
            text = "".join(pieces[k:k + tokens])
            k += tokens
            f.write(f"{rows:4} {tokens:4} {'x' if tokens < rows else '.'} {json.dumps(text, ensure_ascii=False)}\n")


def main():
    args = sys.argv[1:]
    exe = args[0]
    opts = dict(a.split("=", 1) for a in args[1:] if "=" in a)
    modes = opts.get("modes", "off,on").split(",")
    rounds_dir = opts.get("rounds")
    if rounds_dir:
        os.makedirs(rounds_dir, exist_ok=True)
    extra = os.environ.get("REPLAY_ARGS", DEFAULT_ARGS).split()
    file_text = subprocess.run(["git", "-C", ROOT, "show", "7ba1965:" + PATH], capture_output=True, text=True,
                               encoding="utf-8", check=True).stdout.rstrip("\n")
    cases = [(("udiff edit", None), 0.0), (("udiff edit", "cat -n"), 0.0), (("patch edit", None), 0.0),
             (("udiff move", None), 0.0), (("udiff edit", None), 1.0), (("patch edit", None), 1.0),
             (("json rewrite", None), 0.0), (("json edits", None), 0.0), (("json rewrite", None), 1.0),
             (("json edits", None), 1.0), (("rewrite", None), 0.0), (("rewrite, diff word", None), 0.0)]

    def name_of(case, temp):
        return f"{case[0]}, {case[1] or 'as is'}, T {temp:g}"
    if "only" in opts:   # a comma list: the cases whose name holds any of them
        cases = [c for c in cases if any(o in name_of(*c) for o in opts["only"].split(","))]
    if not port_free():
        raise SystemExit(f"port {PORT} is busy: not starting a server")
    results = {}
    for mode in modes:
        emu = mode.startswith("emu")
        forms = mode.split(":", 1)[1] if ":" in mode else "PMS"
        env_extra = {"NIBBLER_DIFF_VIEW": "0", "NIBBLER_JSON_VIEW": "0"} if mode == "off" or emu else {}
        trace = os.path.join(tempfile.gettempdir(), f"copyview_replay_{os.getpid()}_{mode}.trace")
        server = start(exe, extra, trace, env_extra)
        try:
            print(f"--- {mode}")
            print(f"{'case':30} {'tokens':>6} {'rounds':>6} {'tok/round':>9} {'drafts kept / offered':>22} {'tok/s':>7}")
            for case, temp in cases:
                r = once(case_body(file_text, case, temp, emu, forms), trace)
                name = name_of(case, temp)
                results.setdefault(name, {})[mode] = r
                tpr = f"{r['n'] / r['rounds']:.2f}" if r["rounds"] else "?"
                if rounds_dir:
                    fn = "".join(ch if ch.isalnum() else "_" for ch in name + "_" + mode)
                    dump_rounds(os.path.join(rounds_dir, fn + ".txt"), r)
                    with open(os.path.join(rounds_dir, fn + ".reply.txt"), "w", encoding="utf-8") as f:
                        f.write(r["text"])
                print(f"{name:30} {r['n']:6} {r['rounds'] or '?':>6} {tpr:>9} {r['kept']:>10} / {r['offered']:<10} "
                      f"{r['tok_s']:7.1f}", flush=True)
        finally:
            stop(server)
            try:
                os.remove(trace)
            except OSError:
                pass
    if len(modes) > 1:
        print("--- same text in every run")
        for name, by in results.items():
            same = len({r["text"] for r in by.values()}) == 1
            counts = ", ".join(f"{m} {r['n']}" for m, r in by.items())
            print(f"{name:30} {'same' if same else 'DIFFERENT'} ({counts} tokens)")


if __name__ == "__main__":
    main()
