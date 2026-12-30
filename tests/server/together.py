"""together.py - what two models that are loaded side by side cost each other: each one alone, each beside the idle
other, both writing, and one writing while the other reads a long prompt. Greedy replies must be the same texts in all of
these. Needs the models and a GPU, and takes about two minutes; not part of run.py.

usage: python together.py <folder with nibbler and kernels/> <settings file with two models> [seconds of rest]
"""
import os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from support import *

settings, rest = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")), float(sys.argv[3]) if len(sys.argv) > 3 else 10
WRITE = ["Write a C++20 header-only LRU cache with a time limit per entry, thread safe, with a small test program. Only the code.",
         "Write a Python module that parses cron expressions and gives the next run time, with tests. Only the code."]
source = "\n".join(p.read_text(encoding="utf-8") for p in sorted((pathlib.Path(__file__).resolve().parents[2] / "server").rglob("*.cpp")))
READ = source[:300_000] + "\n\nWhat does this code do? Two sentences."
failed = False


class Client:
    def __init__(self, server, model):
        self.server, self.model, self.texts = server, model, {}

    def ask(self, text, limit):
        """The reply's tokens per second, the prompt's, and when each piece came."""
        global failed
        c, r = self.server.request("POST", "/v1/chat/completions", {
            "model": self.model, "messages": [{"role": "user", "content": text}], "max_tokens": limit, "temperature": 0,
            "stream": True, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
        if r.status != 200:
            raise SystemExit(f"{self.model}: {r.read()[:500]}")
        pieces, times, timings = [], [], {}
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:])
            if "error" in d:
                raise SystemExit(f"{self.model}: {d}")
            timings = d.get("timings") or timings
            for choice in d["choices"]:
                piece = choice["delta"].get("content")
                if piece:
                    pieces.append(piece), times.append(time.perf_counter())
        c.close()
        reply = "".join(pieces)
        if self.texts.setdefault(text[-60:], reply) != reply:
            failed = True
            print(f"FAILED  {self.model} wrote another text than before: {text[-60:]!r}")
        return timings["predicted_per_second"], timings["prompt_per_second"], times

    def write(self):
        return statistics.mean(self.ask(t, 700)[0] for t in WRITE)

    def read(self):
        return self.ask(READ, 40)[1]


def gaps(times):
    d = sorted(b - a for a, b in zip(times, times[1:]))
    return f"median {d[len(d) // 2] * 1000:.0f} ms, longest {d[-1] * 1000:.0f} ms"


def server(models, **more):
    folder = tempfile.mkdtemp(prefix="nibbler-together-")
    s = Server("--settings", settings_file(folder, models, sideBySide=True, loadAtStart=False, **more))
    for m in models:
        status, r = s.json("POST", "/models/load?wait=1", {"model": m["name"]})
        if status != 200:
            raise SystemExit(f"{m['name']}: {r}")
    states = {m["id"]: m["state"] for m in s.get("/api/models")["models"]}
    if set(states.values()) != {"loaded"}:
        print("".join(s.log)), s.stop()
        raise SystemExit(f"they are not loaded side by side: {states}")
    return s


names = [m["name"] for m in settings["models"]]
clients = {}
alone = {}
for m in settings["models"]:
    s = server([m])
    c = clients[m["name"]] = Client(s, m["name"])
    c.write()   # not counted
    time.sleep(rest)
    alone[m["name"]] = c.write(), c.read()
    print(f"{m['name']} alone: writes {alone[m['name']][0]:.0f}, reads {alone[m['name']][1]:.0f} tok/s", flush=True)
    s.stop()

s = server(settings["models"])
print("".join(l for l in s.log if "loaded after" in l), end="")
for c in clients.values():
    c.server = s
    c.write()
for n, c in clients.items():
    time.sleep(rest)   # for each: a GPU that is warm from the other model's work is slower
    w, r = c.write(), c.read()
    print(f"{n} beside the idle other: writes {w:.0f} ({w / alone[n][0]:.0%}), reads {r:.0f} tok/s ({r / alone[n][1]:.0%})", flush=True)
time.sleep(rest)
both = at_once(*[c.write for c in clients.values()])
shares = [w / alone[n][0] for n, w in zip(names, both)]
print("both write: " + ", ".join(f"{n} {w:.0f} tok/s ({x:.0%})" for n, w, x in zip(names, both, shares)) + f"; together {sum(shares):.0%}", flush=True)
for writer, reader in (names, names[::-1]):
    (w, _, times), r = at_once(lambda: clients[writer].ask(WRITE[0], 700), clients[reader].read)
    print(f"{writer} writes while {reader} reads: {w:.0f} tok/s ({w / alone[writer][0]:.0%}), between two pieces {gaps(times)}; "
          f"{reader} reads {r:.0f} tok/s ({r / alone[reader][1]:.0%})", flush=True)
if s.stop() != 0:
    failed = True
    print("FAILED  the server did not end cleanly")
print("FAILED" if failed else "the same texts everywhere")
sys.exit(failed)
