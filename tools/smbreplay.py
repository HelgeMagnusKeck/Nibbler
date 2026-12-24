# smbreplay.py - SparkModelBench's serving lanes replayed by our own client against a running server, so our numbers
# can be set beside the board's on the board's own terms: RigMark protocol 1.3.0's decode, prefill and concurrency
# lanes and Enntity's staggered C4 (SparkModelBench protocol 2). Written from the protocols' descriptions; RigMark's
# prompts are read from its prompts.json (give the file: nothing of theirs is copied here). The quality lane (Docker),
# fidelity (echo prompt logprobs, not served) and the needles (their seeded tables) are not replayed.
#
#   python -I tools/smbreplay.py --url http://127.0.0.1:<port> --prompts <rigmark>/prompts.json
#          [--lanes decode,prefill,concurrency,c4] [--out result.json] [--quick] [other options: --help]
#
# Lanes (defaults as the board runs them):
# - decode: the corpus' code, prose and structured prompts, 5 runs each, temperature 0, top_p 1, seed 20260905,
#   reasoning_effort low, cap 8,192; rate = (completion tokens - 1) / (last - first output event, reasoning included);
#   median / min / max / p90 and the pooled rate; gates: finish "stop", a visible answer, [DONE]; structured: the array.
# - prefill: exact token-id prompts from /tokenize (a nonce line, then the corpus' unit repeated) at 8K .. 256K, 3 pairs
#   of a cold read with a fresh random cache_salt and its immediate replay; rate = prompt tokens / TTFT. Beside it the
#   server's own prompt clock (timings.prompt_per_second), the difference between a TTFT figure and a server-timed one.
#   A cold read must reuse nothing: usage.prompt_tokens_details.cached_tokens, else timings.cache_n. Nibbler's raw
#   completions report neither (their usage keeps Basalt's form, their stream has no timings): its reads show "not
#   reported" here, and RigMark itself would call them unverified.
# - concurrency: 1 / 2 / 4 / 8 code requests released through a barrier, distinct nonces, 256 tokens, 3 rounds;
#   aggregate = all completion tokens / wall time (prefill and scheduling included).
# - c4: 4 different ~16K-token prompts (a salt line, filler lines "context-<stream>-<n>: <four words>", a request for a
#   numbered field guide on one of four topics) sent 1 s apart, 400 tokens each, thinking off, temperature 0; one
#   warm-up, 3 measured rounds: wall time, each stream's TTFT and its longest gap between visible pieces. The board asks
#   for ignore_eos; a server without it (ours) may stop early, so the tokens written are reported (the board's portable
#   form allows natural stops).
# Every lane logs the GPU's SM clock, power and temperature (nvidia-smi, every 0.5 s; LEVERS 62: reads are power-bound).
# The tool never starts or stops a server.
import argparse
import hashlib
import http.client
import json
import os
import secrets
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

NONCE_VERSION = "1.1.0"   # RigMark protocol 1.2-1.3 keep 1.1's nonces: the same prompts as the board's
WORDS = ("amber", "basalt", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kestrel",
         "lantern", "meadow", "nickel", "orchid", "pewter", "quartz", "russet", "saffron", "timber", "umber", "velvet",
         "willow", "zephyr")
TOPICS = ("how bridges carry their loads", "the life cycle of stars", "soil, compost and garden beds",
          "the history of written numbers")


def nonce(cid, *parts):
    return hashlib.sha256(":".join((NONCE_VERSION, cid, *map(str, parts))).encode()).hexdigest()[:32]


def summary(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    return {"median": round(statistics.median(v), 3), "min": round(v[0], 3), "max": round(v[-1], 3),
            "p90": round(v[round((len(v) - 1) * 0.9)], 3), "n": len(v)}


class Client:
    def __init__(self, url, timeout):
        u = urllib.parse.urlsplit(url)
        self.host, self.port, self.timeout = u.hostname, u.port or 80, timeout

    def conn(self):
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def get(self, path):
        c = self.conn()
        c.request("GET", path)
        r = c.getresponse()
        return r.status, json.loads(r.read() or b"{}")

    def post(self, path, body):
        c = self.conn()
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, json.loads(r.read() or b"{}")

    def stream(self, path, body, t_start=None):
        """One streamed request; times of every output event (reasoning and visible), the usage and the timings."""
        c = self.conn()
        start = t_start if t_start is not None else time.perf_counter()
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            return {"error": f"HTTP {r.status}: {r.read()[:300]!r}"}
        row = {"events": [], "visible": [], "text": "", "reasoning_chars": 0, "finish": None, "done": False,
               "usage": None, "timings": None}
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                row["done"] = True
                break
            ev = json.loads(data)
            if isinstance(ev.get("usage"), dict):
                row["usage"] = ev["usage"]
            if isinstance(ev.get("timings"), dict):
                row["timings"] = ev["timings"]
            ch = ev.get("choices") or []
            if not ch:
                continue
            if ch[0].get("finish_reason"):
                row["finish"] = ch[0]["finish_reason"]
            d = ch[0].get("delta") or {}
            reas = (d.get("reasoning_content") or "") + (d.get("reasoning") or "")
            vis = d.get("content") or ch[0].get("text") or ""
            if reas or vis:
                now = time.perf_counter() - start
                row["events"].append(now)
                if vis:
                    row["visible"].append(now)
                row["text"] += vis
                row["reasoning_chars"] += len(reas)
        u = row["usage"] or {}
        row["completion_tokens"] = u.get("completion_tokens")
        row["prompt_tokens"] = u.get("prompt_tokens")
        row["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        row["cached_from"] = "usage" if row["cached_tokens"] is not None else None
        if row["cached_tokens"] is None and isinstance(row["timings"], dict) and "cache_n" in row["timings"]:
            # our raw completions keep Basalt's usage (no prompt_tokens_details); RigMark would call the read
            # unverified, the server's timings still say how much was reused
            row["cached_tokens"], row["cached_from"] = row["timings"]["cache_n"], "timings"
        ev = row["events"]
        row["ttft_s"] = ev[0] if ev else None
        n = row["completion_tokens"] or 0
        row["decode_s"] = ev[-1] - ev[0] if len(ev) >= 2 else None
        row["decode_tok_s"] = (n - 1) / row["decode_s"] if row["decode_s"] and n > 1 else None
        vis = row["visible"]
        row["max_visible_gap_s"] = max((b - a for a, b in zip(vis, vis[1:])), default=None)
        t = row["timings"] or {}
        row["server_prompt_per_second"] = t.get("prompt_per_second")
        row["server_predicted_per_second"] = t.get("predicted_per_second")
        row["draft_n"], row["draft_accepted"] = t.get("draft_n"), t.get("draft_n_accepted")
        row["n_events"] = len(ev)
        del row["events"], row["visible"]
        return row


class GpuLog:
    """nvidia-smi samples (SM clock MHz, power W, temperature C, utilization %) of GPU 0 while a lane runs."""

    def __init__(self):
        self.samples, self.proc, self.th = [], None, None

    def __enter__(self):
        try:
            self.proc = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=clocks.sm,power.draw,temperature.gpu,"
                                          "utilization.gpu", "--format=csv,noheader,nounits", "-lms", "500"],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return self
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            v = [x.strip() for x in line.split(",")]
            try:
                self.samples.append(tuple(float(x) for x in v[:4]))
            except ValueError:
                pass

    def __exit__(self, *a):
        if self.proc:
            self.proc.terminate()
            self.proc.wait()

    def report(self):
        busy = [s for s in self.samples if s[3] >= 50] or self.samples
        if not busy:
            return None
        clk, pw, tc = [s[0] for s in busy], [s[1] for s in busy], [s[2] for s in self.samples]
        return {"samples": len(self.samples), "busy": len(busy), "sm_mhz_median": statistics.median(clk),
                "sm_mhz_min": min(clk), "power_w_median": round(statistics.median(pw), 1), "power_w_max": max(pw),
                "temp_c_max": max(tc)}


def gpu_line(g):
    return (f"  GPU: SM {g['sm_mhz_median']:.0f} MHz median (min {g['sm_mhz_min']:.0f}), {g['power_w_median']} W median "
            f"(max {g['power_w_max']}), {g['temp_c_max']} C max, {g['busy']} of {g['samples']} samples busy") if g else ""


def chat_body(a, model, prompt, max_tokens, seed, extra):
    b = {"model": model, "messages": [{"role": "system", "content": a.corpus["system"]},
                                      {"role": "user", "content": prompt}],
         "temperature": 0.0, "top_p": 1.0, "seed": seed, "max_tokens": max_tokens, "stream": True,
         "stream_options": {"include_usage": True}}
    b.update(extra)
    return b


def structured_ok(text):
    try:
        v = json.loads(text)
    except ValueError:
        return False
    return (isinstance(v, list) and len(v) == 50 and
            all(isinstance(o, dict) and set(o) == {"index", "square"} and o["index"] == i + 1 and
                type(o["square"]) is int and o["square"] == (i + 1) ** 2 for i, o in enumerate(v)))


def lane_decode(a, cl, model):
    out = {}
    extra = {"reasoning_effort": a.effort} if a.effort != "default" else {}
    for name, prompt in a.corpus["workloads"].items():
        rows = []
        for i in range(a.runs):
            text = f"Request nonce: {nonce(a.cid, 'decode', name, i + 1)}\n\n{prompt}"
            r = cl.stream("/v1/chat/completions", chat_body(a, model, text, a.cap, a.seed, extra))
            if "error" in r:
                print(f"  decode/{name} {i + 1}: {r['error']}")
                rows.append(r)
                continue
            r["gate"] = bool(r["finish"] == "stop" and r["text"].strip() and r["done"] and
                             (name != "structured" or structured_ok(r["text"].strip())))
            r["run"] = i + 1
            r["text_sha256"] = hashlib.sha256(r["text"].encode()).hexdigest()
            r["text_chars"] = len(r["text"])
            del r["text"]
            rows.append(r)
            kept = (f", drafts kept {r['draft_accepted']} / {r['draft_n']}, {r['completion_tokens'] / max(1, r['completion_tokens'] - r['draft_accepted']):.2f} tok/round"
                    if r.get("draft_n") is not None and r.get("draft_accepted") is not None and r["completion_tokens"] else "")
            print(f"  decode/{name} {i + 1}: {r['decode_tok_s'] or 0:.1f} tok/s, TTFT {r['ttft_s'] or 0:.3f} s, "
                  f"{r['completion_tokens']} tokens ({r['reasoning_chars']} reasoning chars), gate "
                  f"{'ok' if r['gate'] else 'FAILED'}, server {r['server_predicted_per_second'] or 0:.1f} tok/s{kept}")
        ok = [r for r in rows if "error" not in r]
        pooled_n = sum(max(0, (r["completion_tokens"] or 0) - 1) for r in ok if r["decode_s"])
        pooled_s = sum(r["decode_s"] for r in ok if r["decode_s"])
        out[name] = {"runs": rows, "decode_tok_s": summary([r["decode_tok_s"] for r in ok]),
                     "pooled_tok_s": round(pooled_n / pooled_s, 3) if pooled_s else None,
                     "gates_passed": sum(1 for r in ok if r["gate"]), "ttft_s": summary([r["ttft_s"] for r in ok])}
        s = out[name]["decode_tok_s"]
        if s:
            print(f"decode/{name}: median {s['median']:.1f} tok/s (min {s['min']:.1f}, max {s['max']:.1f}), pooled "
                  f"{out[name]['pooled_tok_s']:.1f}, gates {out[name]['gates_passed']} / {a.runs}")
    return out


def tokenize(cl, text):
    st, r = cl.post("/tokenize", {"prompt": text, "add_special_tokens": False})
    if st != 200 or "tokens" not in r:   # llama.cpp's field name, for servers that do not take vLLM's
        st, r = cl.post("/tokenize", {"content": text})
    if st != 200:
        raise SystemExit(f"/tokenize: HTTP {st} {r}")
    return r["tokens"]


def lane_prefill(a, cl, model, n_ctx):
    out = {}
    unit = tokenize(cl, a.corpus["prefill_unit"])
    for depth in a.depths:
        if n_ctx and depth + 8 > n_ctx:
            print(f"prefill/{depth}: skipped, the server's context is {n_ctx}")
            continue
        cold, warm = [], []
        for i in range(a.pairs):
            ids = tokenize(cl, f"Unique cold-prefill nonce {nonce(a.cid, 'prefill', depth, i + 1)}.\n")[:depth]
            while len(ids) < depth:
                ids += unit[:depth - len(ids)]
            salt = secrets.token_urlsafe(32)
            body = {"model": model, "prompt": ids, "add_special_tokens": False, "max_tokens": 8, "ignore_eos": True,
                    "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}, "cache_salt": salt}
            pair = []
            for kind in ("cold", "replay"):
                r = cl.stream("/v1/completions", body)
                if "error" in r:
                    raise SystemExit(f"prefill/{depth}: {r['error']} (token-id prompts need a server that takes them)")
                if r["prompt_tokens"] != depth:
                    raise SystemExit(f"prefill/{depth}: the server counted {r['prompt_tokens']} prompt tokens")
                r["rate"] = depth / r["ttft_s"] if r["ttft_s"] else None
                del r["text"]
                pair.append(r)
            if pair[0]["cached_tokens"]:
                raise SystemExit(f"prefill/{depth}: the cold read reports {pair[0]['cached_tokens']} cached tokens")
            cold.append(pair[0])
            warm.append(pair[1])
            sv = pair[0]["server_prompt_per_second"]
            print(f"  prefill/{depth} {i + 1}: cold {pair[0]['rate']:.0f} tok/s (TTFT {pair[0]['ttft_s']:.3f} s, server "
                  f"{f'{sv:.0f}' if sv else 'not reported'}), replay TTFT {pair[1]['ttft_s']:.3f} s "
                  f"({pair[1]['cached_tokens'] if pair[1]['cached_tokens'] is not None else 'not reported'} cached)")
        out[str(depth)] = {"cold": cold, "replay": warm, "cold_rate": summary([r["rate"] for r in cold]),
                           "cold_ttft_s": summary([r["ttft_s"] for r in cold]),
                           "server_rate": summary([r["server_prompt_per_second"] for r in cold]),
                           "replay_ttft_s": summary([r["ttft_s"] for r in warm])}
        s, v = out[str(depth)]["cold_rate"], out[str(depth)]["server_rate"]
        timed = "%.0f" % v["median"] if v else "not reported"
        print(f"prefill/{depth}: cold {s['median']:.0f} tok/s median (TTFT-based), server-timed {timed}, replay TTFT "
              f"{out[str(depth)]['replay_ttft_s']['median']:.3f} s")
    return out


def lane_concurrency(a, cl, model):
    out = {}
    extra = {"reasoning_effort": a.effort} if a.effort != "default" else {}
    prompt = a.corpus["workloads"]["code"]
    for level in a.levels:
        rounds = []
        for k in range(a.rounds):
            bar = threading.Barrier(level)
            res = [None] * level

            def one(s):
                text = f"Request nonce: {nonce(a.cid, 'concurrency', 'code', level, k + 1, s + 1)}\n\n{prompt}"
                body = chat_body(a, model, text, a.conc_tokens, a.seed + s, extra)
                bar.wait()
                res[s] = cl.stream("/v1/chat/completions", body)

            t0 = time.perf_counter()
            th = [threading.Thread(target=one, args=(s,)) for s in range(level)]
            for t in th:
                t.start()
            for t in th:
                t.join()
            wall = time.perf_counter() - t0
            for r in res:
                r.pop("text", None)
            n = sum(r.get("completion_tokens") or 0 for r in res)
            rounds.append({"wall_s": wall, "completion_tokens": n, "aggregate_tok_s": n / wall, "streams": res})
            print(f"  concurrency/{level} {k + 1}: {n / wall:.1f} tok/s aggregate, median stream "
                  f"{statistics.median([r.get('decode_tok_s') or 0 for r in res]):.1f} tok/s, wall {wall:.2f} s")
        streams = [r for rd in rounds for r in rd["streams"]]
        out[str(level)] = {"rounds": rounds, "aggregate_tok_s": summary([r["aggregate_tok_s"] for r in rounds]),
                           "stream_decode_tok_s": summary([r.get("decode_tok_s") for r in streams]),
                           "stream_ttft_s": summary([r.get("ttft_s") for r in streams])}
        print(f"concurrency/{level}: {out[str(level)]['aggregate_tok_s']['median']:.1f} tok/s aggregate (median of "
              f"{a.rounds})")
    return out


def c4_prompt(cl, stream, salt, depth):
    head = (f"Benchmark salt: {salt}\nThe numbered reference lines below are context only; read them, then answer the "
            "request that follows them.\n")
    tail = (f"\nRequest: write a dense, numbered field guide of short, concrete facts about {TOPICS[stream]}. Keep "
            "going with new facts until you are stopped.")

    def line(i):
        w = [WORDS[(i * 7 + stream * 5 + j * 3) % len(WORDS)] for j in range(4)]
        return f"context-{stream}-{i}: {' '.join(w)}\n"

    per_line = len(tokenize(cl, "".join(line(i) for i in range(100, 200)))) / 100.0
    fixed = len(tokenize(cl, head + tail)) + 30   # + the chat template's tokens
    n = max(1, int((depth - fixed) / per_line))
    return head + "".join(line(i) for i in range(n)) + tail


def lane_c4(a, cl, model):
    reps = []
    for rep in range(a.c4_reps + 1):   # rep 0: the warm-up, not counted
        salt = secrets.token_hex(12)
        prompts = [c4_prompt(cl, s, f"{salt}-{s}", a.c4_depth) for s in range(4)]
        res = [None] * 4
        t0 = time.perf_counter()

        def one(s):
            time.sleep(max(0.0, t0 + s * a.c4_interval - time.perf_counter()))
            start = time.perf_counter()
            body = {"model": model, "messages": [{"role": "user", "content": prompts[s]}], "temperature": 0.0,
                    "max_tokens": a.c4_output, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False},
                    "stream": True, "stream_options": {"include_usage": True}}
            r = cl.stream("/v1/chat/completions", body, start)
            r["start_s"] = start - t0
            r["end_s"] = time.perf_counter() - t0
            r.pop("text", None)
            res[s] = r

        th = [threading.Thread(target=one, args=(s,)) for s in range(4)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        wall = max(r["end_s"] for r in res)
        rec = {"rep": rep, "warmup": rep == 0, "wall_s": wall, "streams": res}
        reps.append(rec)
        print(f"  c4 {'warm-up' if rep == 0 else rep}: wall {wall:.2f} s; per stream (prompt tokens, TTFT, tokens, longest "
              "visible gap): " + "; ".join(f"{r.get('prompt_tokens')}, {r.get('ttft_s') or 0:.2f} s, "
                                           f"{r.get('completion_tokens')}, {r.get('max_visible_gap_s') or 0:.3f} s"
                                           for r in res))
    m = [r for r in reps if not r["warmup"]]
    out = {"reps": reps, "wall_s": summary([r["wall_s"] for r in m]),
           "ttft_s": summary([s.get("ttft_s") for r in m for s in r["streams"]]),
           "max_visible_gap_s": summary([s.get("max_visible_gap_s") for r in m for s in r["streams"]]),
           "tokens": summary([s.get("completion_tokens") for r in m for s in r["streams"]])}
    print(f"c4: wall {out['wall_s']['median']:.2f} s median, TTFT median {out['ttft_s']['median']:.2f} s (max "
          f"{out['ttft_s']['max']:.2f}), longest visible gap {out['max_visible_gap_s']['max']:.3f} s, tokens per stream "
          f"{out['tokens']['min']:.0f}-{out['tokens']['max']:.0f}")
    return out


def ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser(description="SparkModelBench's serving lanes against a running server")
    p.add_argument("--url", required=True, help="the server, e.g. http://127.0.0.1:8099")
    p.add_argument("--prompts", required=True, help="RigMark's prompts.json (the corpus of protocol 1.3.0)")
    p.add_argument("--lanes", default="decode,prefill,concurrency,c4")
    p.add_argument("--model", help="model id (default: the server's first)")
    p.add_argument("--comparison-id", dest="cid", default="sparkmodelbench-v1")
    p.add_argument("--effort", default="low", help="reasoning_effort of the chat lanes ('default': none sent)")
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--cap", type=int, default=8192)
    p.add_argument("--depths", type=ints, default=ints("8192,32768,65536,131072,262144"))
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--levels", type=ints, default=ints("1,2,4,8"))
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--conc-tokens", type=int, default=256)
    p.add_argument("--c4-depth", type=int, default=16384)
    p.add_argument("--c4-output", type=int, default=400)
    p.add_argument("--c4-interval", type=float, default=1.0)
    p.add_argument("--c4-reps", type=int, default=3)
    p.add_argument("--quick", action="store_true", help="1 decode run, 1 prefill pair, 1 round, 1 C4 rep: a smoke test")
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--out", help="write every row as JSON")
    a = p.parse_args()
    if a.quick:
        a.runs, a.pairs, a.rounds, a.c4_reps = 1, 1, 1, 1
    raw = open(a.prompts, "rb").read()
    a.corpus = json.loads(raw)
    cl = Client(a.url, a.timeout)
    st, models = cl.get("/v1/models")
    model = a.model or (models.get("data") or [{}])[0].get("id")
    st, health = cl.get("/health")
    n_ctx = health.get("max_context") if st == 200 else None
    print(f"server {a.url}: model {model}, context {n_ctx}; corpus sha256 {hashlib.sha256(raw).hexdigest()[:16]}, "
          f"comparison id {a.cid}, effort {a.effort}")
    result = {"tool": "smbreplay", "url": a.url, "model": model, "n_ctx": n_ctx,
              "corpus_sha256": hashlib.sha256(raw).hexdigest(), "comparison_id": a.cid, "effort": a.effort,
              "settings": {k: v for k, v in vars(a).items() if k not in ("corpus",)}, "lanes": {}, "gpu": {}}
    lanes = {"decode": lambda: lane_decode(a, cl, model), "prefill": lambda: lane_prefill(a, cl, model, n_ctx),
             "concurrency": lambda: lane_concurrency(a, cl, model), "c4": lambda: lane_c4(a, cl, model)}
    for name in a.lanes.split(","):
        t0 = time.perf_counter()
        with GpuLog() as g:
            result["lanes"][name] = lanes[name]()
        result["gpu"][name] = g.report()
        print(f"{name}: {time.perf_counter() - t0:.0f} s" + ("\n" + gpu_line(result["gpu"][name]) if g.report() else ""))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
