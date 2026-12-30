"""serve_tests.py - the server program with one small model: the command line and the settings file, answers in one piece
and as streams, refusals, several requests at once, clients that go away, and the clean stop. No GPU.

usage: python serve_tests.py <folder with nibbler and kernels/>
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from support import *


def errors_of(*args):
    code, _, err = run(*args)
    return code, [l for l in err.splitlines() if l.startswith("error: ")]


def command_line():
    code, out, _ = run("--version")
    check(code == 0 and out.startswith("nibbler ") and "\nfake " in out, "--version names the server and the kernels", out)
    code, out, _ = run("--help")
    check(code == 0 and "--port" in out and "Kernel fake" in out and "--round-ms" in out, "--help lists all option tables")
    code, out, _ = run("--describe")
    fake = next((k for k in json.loads(out)["kernels"] if k["name"] == "fake"), {}) if code == 0 else {}
    check(fake.get("gpu", "") is None and [(o["name"], o["key"], o["kind"], o["default"]) for o in fake["options"]] ==
          [("context", "context", "integer", "4096"), ("slots", "slots", "integer", "2"), ("round-ms", "roundMs", "real", "0")],
          "--describe has the kernels and their options", out)
    check(all(o["section"] == "" and o["changes_output"] is False for o in fake["options"]), "none of them is in a section", out)
    code, lines = errors_of("--model", FAKE, "--default-model", "nonsense")
    check(code == 1 and len(lines) == 1 and "nonsense" in lines[0], "a default model that is not there", lines)
    code, out, _ = run("--model", FAKE, "--context", "512", "--slots=3", "--plan")
    plan = json.loads(out) if code == 0 else {}
    check(plan.get("context") == 512 and plan.get("slots") == 3 and plan.get("kernel") == "fake", "--plan prints the need", out)
    for args, word in (([], "--model"), (["--model", BIN], "no kernel can load"), (["x"], "'x'"), (["--model", FAKE, "--port", "x"], "--port"),
                       (["--model", FAKE, "--port", "70000"], "65535"), (["--model", FAKE, "--plan=1"], "--plan"),
                       (["--model", FAKE, "--nothing"], "nothing"), (["--model", FAKE, "--slots", "many"], "slots"),
                       (["--model", FAKE, "--context", "1"], "context"), (["--model", FAKE, "--kernel", "none"], "none"),
                       (["--model", FAKE, "--unknown-model", "maybe"], "default|error"),
                       (["--model", FULL, "--load-fail", "the disk is on fire"], "the disk is on fire")):
        code, lines = errors_of(*args)
        check(code == 1 and len(lines) == 1 and word in lines[0], f"{' '.join(map(str, args[-2:])) or 'no arguments'}: {lines[:1]}")


def settings():
    with tempfile.TemporaryDirectory() as folder:
        good = {"name": "a", "dir": str(FAKE)}
        for text, word in (("{", "line 1"), ("[]", "object"), ({"modles": []}, "modles"), ({"models": []}, "no models"),
                           ({"models": [{}]}, "'dir'"), ({"models": [{"dir": 5}]}, "'dir'"),
                           ({"models": [good, good]}, "two models"), ({"models": [{**good, "size": 1}]}, "'size'"),
                           ({"models": [good], "port": "x"}, "port"), ({"models": [good], "defaultModel": "b"}, "'b'"),
                           ({"models": [good], "allowedHosts": "x"}, "list")):
            path = pathlib.Path(folder) / "s.json"
            path.write_text(text if isinstance(text, str) else json.dumps(text))
            code, lines = errors_of("--settings", path)
            check(code == 1 and len(lines) == 1 and word in lines[0], f"settings {str(text)[:50]}: {lines[:1]}")
        path = settings_file(folder, [{**good, "options": {"context": 256, "roundMs": 1.5}}, {"dir": str(FAKE)}])
        code, lines = errors_of("--settings", path, "--context", "9")
        check(code == 1 and "--context" in lines[0] and "file" in lines[0], f"a kernel's option beside the file: {lines[:1]}")
        code, lines = errors_of("--settings", path, "--model", FAKE)
        check(code == 1 and "exclude" in lines[0], "both --settings and --model")
        code, out, _ = run("--settings", path, "--plan")
        plans = json.loads(out)
        check([(p["model"], p["context"]) for p in plans] == [("a", 256), ("fake", 4096)], "options by their names in the file", plans)
        path.write_text("\ufeff" + path.read_text(), encoding="utf-8")
        s = Server("--settings", path, "--default-model", "fake")
        check(s.get("/api/models")["default"] == "fake", "an argument wins over the file")
        check([m["options"] for m in s.get("/api/models")["models"]] == [{"context": "256", "roundMs": "1.5"}, {}],
              "/api/models has the options the file sets", s.get("/api/models"))
        check({k["name"] for k in s.get("/api/kernels")["kernels"]} >= {"fake", "fake-full"}, "/api/kernels")
        check(s.stop() == 0, "a clean stop with a settings file")


def plan_beside_a_server():
    def freed(port, *args):
        code, out, _ = run("--model", FULL, "--port", port, *args, "--plan")
        return json.loads(out)["detail"]["freed"] if code == 0 else out

    s = Server("--api-key", "secret")
    status, held = s.json("GET", "/api/memory", headers={"Authorization": "Bearer secret"})
    check(status == 200 and held["gpus"] == {} and 1 << 20 < held["ram"] < 1 << 30, "/api/memory", held)
    n = freed(s.port, "--api-key", "secret")
    check(isinstance(n, int) and n > 1 << 20, "--plan counts what a running server holds as free", n)
    check(freed(s.port, "--api-key", "wrong") == 0, "but not without its key")
    check(s.stop() == 0 and freed(s.port, "--api-key", "secret") == 0, "and nothing when no server runs")


def answers(s):
    text = 'Grüße, "world" \\ 😀 and\nthe rest'
    status, r = s.chat(text)
    m = r["choices"][0]["message"] if status == 200 else r
    check(m.get("content") == text and "reasoning_content" not in m and r["choices"][0]["finish_reason"] == "stop",
          "a reply in one piece", r)
    u = r["usage"]
    check(u["completion_tokens"] > 3 and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], "its token counts")
    check(r["model"] == "fake" and r["timings"]["predicted_n"] == u["completion_tokens"], "its model and timings", r)
    status, r = s.chat(text, reasoning_effort="high")
    m = r["choices"][0]["message"]
    check(m["content"] == text and m["reasoning_content"], "a reply with thinking", r)
    status, r = s.chat("one two three four five", max_tokens=2)
    check(r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 2, "max_tokens", r)

    st = s.chat_stream(text, reasoning_effort="low", stream_options={"include_usage": True})
    check(st.events[-1][1] == "[DONE]" and st.text() == text and st.text("reasoning_content") and len(st.deltas()) > 5,
          "the same as a stream", st.events)
    last = st.chunks()[-1]
    check(last["choices"] == [] and last["usage"]["completion_tokens"] > 3 and st.reason() == "stop"
          and len({c["id"] for c in st.chunks()}) == 1, "the stream's end, its usage and its one id", st.events[-3:])
    check(st.headers["X-Request-Id"] == last["id"] and st.headers["Cache-Control"] == "no-cache", "the stream's headers")

    r = s.json("POST", "/v1/completions", {"prompt": "a b c", "best_of": 1, "echo": False, "suffix": None})[1]
    check(r["choices"][0]["text"] and r["timings"]["predicted_n"] and "cached_tokens" in r["usage"]["prompt_tokens_details"],
          "a text completion", r)
    tokens = s.json("POST", "/tokenize", {"content": text})[1]["tokens"]
    check(s.json("POST", "/detokenize", {"tokens": tokens})[1] == {"content": text}, "/tokenize and back", tokens)
    for wrong in ({}, {"tokens": "abc"}, {"tokens": [-1]}):
        check(s.json("POST", "/detokenize", wrong)[0] == 400, f"/detokenize {wrong}")
    r = s.json("POST", "/apply-template", {"messages": [{"role": "user", "content": "hello"}]})[1]
    check("hello" in r["prompt"] and r["token_count"] > 1, "/apply-template", r)
    shorter = s.json("POST", "/apply-template", {"messages": [{"role": "user", "content": "hello"}], "add_generation_prompt": False})[1]
    check(r["prompt"].startswith(shorter["prompt"]) and shorter["token_count"] < r["token_count"], "and without the reply's beginning", shorter)
    r = s.json("POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hello"}]})[1]
    check(r["input_tokens"] > 1, "count_tokens", r)


def refusals(s):
    ask = {"messages": [{"role": "user", "content": "x"}]}
    for body, word in (("{", "JSON"), ("[]", "object"), ({}, "messages"), ({"messages": []}, "messages"),
                       ({"messages": "x"}, "messages"), ({**ask, "temperature": "hot"}, "temperature"),
                       ({**ask, "temperature": -1}, "temperature"), ({**ask, "top_p": 0}, "top_p"), ({**ask, "top_p": 1e-60}, "top_p"),
                       ({**ask, "temperature": 1e300}, "temperature"), ({**ask, "top_k": 1.5}, "top_k"),
                       ({**ask, "max_tokens": -5}, "max_tokens"), ({**ask, "stop": 5}, "stop"), ({**ask, "n": 2}, "n:"),
                       ({**ask, "seed": "x"}, "seed"), ({**ask, "top_logprobs": 21}, "top_logprobs"),
                       ({**ask, "logprobs": True}, "logprobs"), ({**ask, "logit_bias": {"5": 1}}, "logit_bias"),
                       ({**ask, "cache_salt": 5}, "cache_salt"), ({**ask, "cache_prompt": 1}, "cache_prompt"),
                       ({**ask, "stream_options": 5}, "stream_options"), ({**ask, "thinking": {"budget_tokens": "x"}}, "budget"),
                       ({**ask, "response_format": {"type": "json_object"}}, "response_format"),
                       ({**ask, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png(4, 4, (1, 2, 3))}}]}]},
                        "picture"),
                       ({**ask, "tools": [{"type": "function", "function": {"name": "f"}}]}, "tools: this model")):
        status, r = s.json("POST", "/v1/chat/completions", body)
        check(status == 400 and word in r["error"]["message"], f"400: {r['error']['message'][:100]}", r)
    status, r = s.chat("x " * 5000)
    check(status == 400 and r["error"]["code"] == "context_length_exceeded", f"a long prompt: {r['error']['message'][:100]}")
    status, r = s.chat("x", max_tokens=4090)
    check(status == 400 and r["error"]["code"] == "context_length_exceeded", f"a long reply: {r['error']['message'][:120]}")
    status, r = s.json("POST", "/v1/completions", {"prompt": ["a", "b"]})
    check(status == 400 and "prompt" in r["error"]["message"], "two prompts at once", r)
    for field, value in (("echo", True), ("suffix", "end"), ("best_of", 3), ("logprobs", 1.5), ("logprobs", 3)):
        status, r = s.json("POST", "/v1/completions", {"prompt": "a", field: value})
        check(status == 400 and r["error"]["message"].startswith(field + ":"), f"a text completion with {field} {value}", r)
    status, r = s.json("POST", "/v1/completions", {"prompt": [1, 1 << 30]})
    check(status == 400 and "token ids" in r["error"]["message"], "a token nobody has", r)
    status, r = s.json("POST", "/v1/messages", {"messages": []})
    check(status == 400 and r["type"] == "error", "an error in Anthropic's form", r)
    status, r = s.json("POST", "/v1/messages/count_tokens", [])
    check(status == 400 and r["type"] == "error", "also for count_tokens", r)
    status, r = s.json("POST", "/v1/responses", {"input": 5})
    check(status == 400 and "code" in r["error"] and "param" in r["error"], "an error in the form of Responses", r)


def paths(s):
    for method, path, status in (("GET", "/nothing", 404), ("POST", "/v1/nothing", 404), ("GET", "/v1/chat/completions", 405),
                                 ("POST", "/props", 405), ("POST", "/v1/embeddings", 501), ("GET", "/v1/files/x", 501),
                                 ("POST", "/models", 501), ("DELETE", "/models", 501), ("GET", "/v1/responses/resp_1", 404),
                                 ("GET", "/v1/models/", 200), ("GET", "/v1/v1/models", 200), ("GET", "/v1/models/fake", 200),
                                 ("GET", "/v1/models/other", 404)):
        got, r = s.json(method, path, {} if method != "GET" else None)
        check(got == status and (status == 200 or r["error"]["message"]), f"{status} for {method} {path}", (got, r))
    c, r = s.request("GET", "/v1/completions")
    r.read(), c.close()
    check(r.headers["Allow"] == "POST", "405 says what is allowed")
    c, r = s.request("HEAD", "/health")
    check(r.status == 200 and r.read() == b"", "HEAD")
    c.close()


def together(s):
    r = at_once(*[lambda i=i: s.chat(f"request number {i} of several") for i in range(12)])
    check(all(content(a) == f"request number {i} of several" for i, a in enumerate(r)),
          "12 requests at once, 2 places: each gets its own reply")


def goes_away():
    s = Server("--slots", "1", "--round-ms", "20")
    long = {"messages": [{"role": "user", "content": "word " * 1000}]}

    def begin(stream):
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=20)
        c.request("POST", "/v1/chat/completions", json.dumps({**long, "stream": stream}), {"Content-Type": "application/json"})
        if stream:
            c.getresponse().readline()
        soon(lambda: any(x["is_processing"] for x in s.get("/slots")))
        return c
    for stream in (True, False):
        begin(stream).close()
        t = time.time()
        status, _ = s.chat("next")     # needs the one place the long reply of 20 s would hold
        check(status == 200 and time.time() - t < 3, f"a client that goes away frees its place (stream {stream}, {time.time() - t:.2f} s)")
    check(soon(lambda: s.get("/v1/status")["activity"] == {"requests": 4, "in_flight": 0}), "nobody is counted as running", s.get("/v1/status"))
    states = [r["state"] for r in s.get("/api/monitor")["requests"]]
    check(states.count("cancelled") == 2 and states.count("completed") == 2, "the monitor knows who left", states)


def stops():
    """A stop while one reply runs as a stream, one in a piece, and one waits for its place."""
    s = Server("--slots", "2", "--round-ms", "20")
    long = "word " * 1000
    box = {}

    def ask(name, call):
        box[name] = call()
    threads = [threading.Thread(target=ask, args=a) for a in (("stream", lambda: s.chat_stream(long)), ("body", lambda: s.chat(long)))]
    for t in threads:
        t.start()
    soon(lambda: sum(x["is_processing"] for x in s.get("/slots")) == 2)
    threads.append(threading.Thread(target=ask, args=("waiting", lambda: s.chat(long))))
    threads[-1].start()
    soon(lambda: s.get("/v1/status")["activity"]["in_flight"] == 3)
    t = time.time()
    code = s.stop()
    seconds = time.time() - t
    for x in threads:
        x.join()
    check(code == 0 and seconds < 3, f"a stop in the middle of replies ends cleanly ({seconds:.1f} s)", code)
    last = [d for _, d in box["stream"].events if d != "[DONE]"][-1]
    check("stopping" in last.get("error", {}).get("message", ""), "the stream is told", last)
    for name in ("body", "waiting"):
        status, r = box[name]
        check(status == 503 and "stopping" in r["error"]["message"], f"the {name} one gets a 503", (status, r))


at_once(command_line, settings, plan_beside_a_server)
server = Server()
answers(server), refusals(server), paths(server), together(server)
check(server.stop() == 0, "a clean stop after requests")
goes_away(), stops()
finish()
