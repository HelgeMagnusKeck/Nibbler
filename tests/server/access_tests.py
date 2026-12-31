"""access_tests.py - who may use the server, and what it tells about its work: the key, host names, web pages, and the
status routes while a request runs. No GPU.

usage: python access_tests.py <folder with nibbler and kernels/>
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from support import *

ASK = {"messages": [{"role": "user", "content": "x"}]}


def key():
    s = Server("--api-key", "secret")
    for headers, status in (({}, 401), ({"Authorization": "Bearer wrong!"}, 401), ({"Authorization": "Bearer secret"}, 200),
                            ({"Authorization": "bearer secret"}, 200), ({"x-api-key": "secret"}, 200), ({"x-api-key": ""}, 401)):
        got = [s.json("GET", "/v1/models", headers=headers)[0], s.json("POST", "/v1/chat/completions", ASK, headers)[0],
               s.json("POST", "/models/load", {"model": "fake"}, headers)[0]]
        check(got == [status] * 3, f"{status} with {headers or 'no key'}", got)
    check(s.json("GET", "/health")[0] == 200 and s.get("/health")["api_key"], "/health needs none")
    c, r = s.request("GET", "/")
    page = r.read().decode()
    check(r.status == 200 and "<html" in page and "script-src" in r.headers["Content-Security-Policy"], "nor does the dashboard page")
    c.close()
    right = {"Authorization": "Bearer secret", "Host": "evil.example", "Origin": "https://evil.example"}
    check(s.json("POST", "/v1/chat/completions", ASK, right)[0] == 200, "with the key any page may ask")
    s.stop()


def pages():
    s = Server("--allowed-host", "box.example", "--allowed-host", ".lan.example", "--trusted-origin", "https://good.example")
    port = s.port
    for host, ok in ((f"localhost:{port}", True), ("127.0.0.1", True), ("[::1]:80", True), ("192.168.7.9", True),
                     ("evil.example", False), ("box.example:80", True), ("a.lan.example", True), ("lan.example", True),
                     ("xlan.example", False), ("127.0.0.1.evil.example", False)):
        status, r = s.json("GET", "/v1/models", headers={"Host": host})
        check(status == (200 if ok else 403), f"host {host}: {status}", r)
    for origin, ok in (("http://localhost:3000", True), ("https://good.example", True), ("https://evil.example", False),
                       ("http://192.168.7.9", False), ("null", False), ("vscode-webview://abc", True),
                       (f"http://127.0.0.1:{port}", True), ("http://box.example.evil.example", False)):
        got = [s.json("POST", path, body, {"Origin": origin})[0] for path, body in
               (("/v1/chat/completions", ASK), ("/models/load", {"model": "fake"}), ("/tokenize", {"content": "x"}))]
        check(got == [200 if ok else 403] * 3, f"page {origin}: {got}")
        ask = {"Origin": origin, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
        c, r = s.request("OPTIONS", "/v1/chat/completions", None, ask)
        r.read(), c.close()
        told = r.headers["Access-Control-Allow-Origin"], r.headers["Access-Control-Allow-Headers"]
        check(r.status == 204 and told == ((origin, "content-type") if ok else (None, None)), "its browser is told the same", told)
        c, r = s.request("GET", "/v1/models", None, {"Origin": origin})
        r.read(), c.close()
        check(r.headers["Access-Control-Allow-Origin"] == (origin if ok else None), "also with an answer")
    for path in ("/v1/chat/completions", "/models/unload"):
        status, _ = s.json("POST", path, {**ASK, "model": "fake"}, {"Origin": "http://localhost:3000", "Content-Type": "text/plain"})
        check(status == 415, f"a page must send JSON to {path}", status)
    check(s.json("POST", "/v1/chat/completions", ASK, {"Content-Type": "text/plain"})[0] == 200, "a program need not say it")
    status, _ = s.json("POST", "/models/load", {"model": "fake"}, {"X-Forwarded-For": "8.8.8.8"})
    check(status == 403, "loading through a proxy", status)
    status, r = s.json("POST", "/v1/messages", ASK, {"Origin": "https://evil.example"})
    check(status == 403 and r["type"] == "error", "a refusal in Anthropic's form", r)
    s.stop()


def views():
    s = Server("--model", FULL, "--round-ms", "5")
    check(s.get("/slots")[0]["state"] == "idle" and len(s.get("/slots")) == 4, "/slots at rest")
    box = []
    text = "!think-long 100\n!say " + "word " * 100
    t = threading.Thread(target=lambda: box.append(s.chat(text, reasoning_effort="low", reasoning_budget_tokens=0, model="my-model",
                                                          tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}])))
    t.start()
    check(soon(lambda: any(x["state"] == "decoding" and x["generated"] > 20 for x in s.get("/slots"))), "/slots shows it writing")
    x = next(x for x in s.get("/slots") if x["is_processing"])
    check(x["model"] == "my-model" and x["path"] == "/v1/chat/completions" and x["api"] == "openai" and x["prompt_tokens"] > 5
          and x["max_tokens"] > 1000 and x["started"] > 1e9, "and what it is", x)
    st = s.get("/v1/status")
    check(st["concurrency"] == {"running": 1, "queued": 0, "serving": 4} and st["activity"]["in_flight"] == 1, "/v1/status counts it", st)
    r = s.get("/api/monitor")
    m = r["requests"][0]
    check(m["state"] == "generating" and m["asked"] == "my-model" and m["model"] == "fake-full", "/api/monitor lists it", m)
    a = s.get("/api/agents")["agents"]
    check(len(a) == 1 and a[0]["active"] and a[0]["slot"] >= 0, "/api/agents shows it", a)
    check(s.get("/api/models")["models"][0]["running"] == 1, "/api/models counts it")
    t.join()
    check(box[0][0] == 200, "it ends well", box)
    st = s.get("/v1/status")
    check(st["activity"] == {"requests": 1, "in_flight": 0}, "then nobody runs", st)
    d = s.get("/api/monitor?id=" + m["id"])
    check(d["state"] == "completed" and "word" in json.dumps(d["output"]) and "word" in json.dumps(d["input"]), "its record is complete", str(d)[:300])
    check(s.get("/api/agents/detail?key=" + a[0]["key"])["lines"], "and the agent has details")
    m = s.get("/metrics")
    last = m["requests"][0] if "requests" in m else m
    check(m["totals"]["requests"] == 1 and m["engine"]["slots"] == 4 and m["engine"]["extras"]["starts"] == 1, "/metrics", m)
    r = s.get("/api/routes?since=0")
    check(r["layers"] == 2 and r["tokens"] and len(r["tokens"][0]["experts"]) == 4 and r["model"] == "fake-full", "/api/routes", str(r)[:300])
    n = r["next"]
    check(s.get(f"/api/routes?since={n}")["tokens"] == [], "nothing new behind the last one")
    p = s.get("/props")
    check(p["default_generation_settings"]["params"]["top_k"] == 40 and p["modalities"] == {"vision": True, "video": True}
          and p["chat_template_caps"]["supports_tool_calls"], "/props", p)
    for path in ("/api/monitor?id=nobody", "/api/agents/detail?key=nobody", "/props?model=nobody"):
        check(s.json("GET", path)[0] == 404, f"404 for {path}")
    check(s.json("GET", "/api/agents?window=x")[0] == 400 and s.json("GET", "/api/routes?since=x")[0] == 400, "400 for wrong numbers")
    check(s.json("POST", "/api/monitor/clear", "")[1] == {"remaining": 0} and s.get("/api/monitor")["requests"] == [], "the monitor is emptied")
    s.chat("x", temperature="hot")
    check(s.get("/api/monitor")["requests"][0]["state"] == "error", "a refused request is listed as an error")
    check(s.stop() == 0, "a clean stop")


at_once(key, pages, views)
finish()
