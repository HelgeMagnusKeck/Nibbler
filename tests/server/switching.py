"""switching.py - what a switch between models costs, with one loaded at a time: requests for each model in turn, so that
every one loads its model and unloads the one before. Greedy replies must be the same texts each time, and the memory in
use must not grow. Needs the models and a GPU, and takes about a minute; not part of run.py.

usage: python switching.py <folder with nibbler and kernels/> <settings file with several models> [rounds]
"""
import os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from support import *

models = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))["models"]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
ASK = ["Write a C++ function that reverses a singly linked list, with a short explanation.",
       "Explain in five sentences how a sailing boat can go against the wind."]
failed = False


def gpu_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(out.stdout.split()[0])


s = Server("--settings", settings_file(tempfile.mkdtemp(prefix="nibbler-switching-"), models, loadAtStart=False))
texts, waits, used, speeds = {}, {}, {}, {}
for i in range(rounds):
    for m in models:
        name = m["name"]
        t = time.perf_counter()
        replies = []
        for text in ASK:
            status, r = s.json("POST", "/v1/chat/completions", {
                "model": name, "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 300,
                "chat_template_kwargs": {"enable_thinking": False}})
            if status != 200:
                raise SystemExit(f"{name}: {status} {r}")
            if not replies:
                took = r["timings"]["prompt_ms"] + r["timings"]["predicted_ms"]
                waits.setdefault(name, []).append(time.perf_counter() - t - took / 1000)
            replies.append(r["choices"][0]["message"]["content"])
            speeds.setdefault(name, []).append(r["timings"]["predicted_per_second"])
        used.setdefault(name, []).append(gpu_mib())
        if texts.setdefault(name, replies) != replies:
            failed = True
            print(f"FAILED  {name} wrote another text in round {i + 1}")
        if used[name][-1] > used[name][0] + 300:
            failed = True
            print(f"FAILED  {name}: {used[name][-1]} MiB in use, {used[name][0]} the first time")
for name in waits:
    print(f"{name}: a request waits {', '.join(f'{x:.1f}' for x in waits[name])} s for the switch; writes "
          f"{statistics.median(speeds[name]):.0f} tok/s; {', '.join(map(str, used[name]))} MiB of the GPU in use")
if s.stop() != 0:
    failed = True
    print("FAILED  the server did not end cleanly")
print("FAILED" if failed else f"the same texts in {rounds} rounds")
sys.exit(failed)
