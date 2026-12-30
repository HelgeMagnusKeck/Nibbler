"""switch_tests.py - several models: the list, using a model by its name, loading and unloading by hand, turns between
clients of different models, and what goes wrong. Two fake kernels, no GPU.

usage: python switch_tests.py <folder with nibbler and kernels/>
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from support import *

home = tempfile.TemporaryDirectory(prefix="nibbler-switch-")


def two(name, full=None, small=None, **more):
    """A server with the models `full` (the default) and `small`."""
    folder = pathlib.Path(home.name) / name
    folder.mkdir()
    path = settings_file(folder, [{"name": "full", "dir": str(FULL), "options": full or {}},
                                  {"name": "small", "dir": str(FAKE), "options": small or {}}], **more)
    return Server("--settings", path)


def state(s, model):
    return next(m["state"] for m in s.get("/api/models")["models"] if m["id"] == model)


def load(s, model, wait=False, headers=None):
    return s.json("POST", "/models/load" + ("?wait=1" if wait else ""), {"model": model}, headers)


def unload(s, model, wait=False):
    return s.json("POST", "/models/unload" + ("?wait=1" if wait else ""), {"model": model})


def hold(s, model, ms=300):
    """A request that runs for a while: the function returned waits for its end and gives the answer."""
    box = []
    t = threading.Thread(target=lambda: box.append(s.chat("!slow 10\n!say " + "x " * (ms // 5), model=model)))
    t.start()
    soon(lambda: any(m["running"] for m in s.get("/api/models")["models"]))
    return lambda: (t.join(), box[0])[1]


def the_list():
    s = two("list", full={"loadMs": 300}, loadAtStart=False)
    r = s.get("/v1/models")
    check(r["object"] == "list" and r["data"] == r["models"] and [m["id"] for m in r["data"]] == ["full", "small"], "both are listed", r)
    m = r["data"][0]
    check(m["object"] == "model" and m["owned_by"] == "nibbler" and m["context_length"] == m["meta"]["n_ctx"] == 8192
          and m["architecture"] == {"input_modalities": ["text", "image", "video"], "output_modalities": ["text"]}
          and m["status"] == {"value": "unloaded"}, "an entry has what is known before the model is loaded", m)
    check(s.get("/models") == r and s.get("/v1/models/small") == r["data"][1], "/models and one entry")
    h = s.get("/health")
    check(h["status"] == "ok" and not h["loaded"] and h["model"] == "full", "/health without a loaded model", h)
    check(s.get("/slots") == [] and s.get("/props")["total_slots"] == 4, "/slots and /props without a loaded model")
    check(load(s, "full") == (200, {"success": True}), "load answers at once")
    check(soon(lambda: s.get("/v1/models")["data"][0]["status"] == {"value": "loading"}, 0.25), "it is loading")
    check(soon(lambda: s.get("/v1/models")["data"][0]["status"] == {"value": "loaded"}), "it is loaded")
    m = s.get("/api/models")["models"][0]
    check(m["idle"] and m["loaded_at"] and m["load_estimate_seconds"] >= 0.3 and m["kernel"]["name"] == "fake-full"
          and "tools" in m["abilities"] and m["error"] is None, "/api/models has the details", m)
    check(len(s.get("/slots")) == 4 and s.get("/slots?model=small") == [] and s.get("/props?model=small")["model_alias"] == "small",
          "a status route can be asked about a model")
    check(s.json("GET", "/slots?model=other")[0] == 404, "but not about one that is not there")
    check(unload(s, "full") == (200, {"success": True}) and soon(lambda: state(s, "full") == "unloaded"), "unload")
    check(s.stop() == 0, "a clean stop with nothing loaded")


def by_request():
    s = two("request")
    check(state(s, "full") == "loaded", "the default model is loaded at the start")
    for model, other in (("small", "full"), ("full", "small")):
        r = [s.json("POST", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "one two"}]}),
             s.json("POST", "/v1/completions", {"model": other, "prompt": "one two"}),
             s.json("POST", "/v1/messages", {"model": model, "max_tokens": 50, "messages": [{"role": "user", "content": "one two"}]}),
             s.json("POST", "/v1/responses", {"model": other, "input": "one two"})]
        check(content(r[0]) == "one two" and r[0][1]["model"] == model, f"{model} by chat completions", r[0])
        check(r[1][0] == 200 and r[1][1]["model"] == other, f"{other} by completions", r[1])
        check(r[2][1]["content"][-1]["text"] == "one two" and r[2][1]["model"] == model, f"{model} by Messages", r[2])
        check(r[3][1]["output"][-1]["content"][0]["text"] == "one two" and r[3][1]["model"] == other, f"{other} by Responses", r[3])
    check(s.chat("x")[1]["model"] == "full" and s.chat("x", model="gpt-9")[1]["model"] == "full", "no name or an unknown one: the default")
    check(s.json("POST", "/tokenize", {"content": "one", "model": "small"})[1] != s.json("POST", "/tokenize", {"content": "one"})[1],
          "each model has its own tokens, loaded or not")
    check(s.chat("x", model="  ")[1]["model"] == "full", "a blank name is no name")
    r = at_once(*[lambda i=i: s.chat(f"number {i}", model=("full", "small")[i % 2]) for i in range(16)])
    check(all(content(a) == f"number {i}" and a[1]["model"] == ("full", "small")[i % 2] for i, a in enumerate(r)),
          "16 clients of two models at the same moment")
    m = s.get("/metrics")
    check(set(m["models"]) == {"full", "small"} and m["totals"]["requests"] == sum(x["requests"] for x in m["models"].values()),
          "/metrics counts for each", m.get("models"))
    check(s.stop() == 0, "a clean stop")


def by_hand():
    s = two("hand", full={"loadMs": 200})
    check(load(s, "full", wait=True) == (200, {"success": True}), "loading a loaded model does nothing")
    done = hold(s, "full")
    status, r = unload(s, "full")
    check(status == 409 and "1 request" in r["error"]["message"], "unloading a busy one is refused", r)
    check(load(s, "small") == (200, {"success": True}) and state(s, "small") == "unloaded", "another one waits for its turn")
    late = []
    t = threading.Thread(target=lambda: late.append(s.chat("late", model="full")))
    t.start()
    check(content(done())[:3] == "x x", "the running request is not disturbed")
    t.join()
    check(content(late[0]) == "late", "who came behind the change gets the model back")
    done = hold(s, "full")
    check(unload(s, "full", wait=True) == (200, {"success": True}) and state(s, "full") == "unloaded", "with wait=1 it waits")
    check(done()[0] == 200, "and the request ended as it should")
    load(s, "full")
    check(unload(s, "full", wait=True)[0] == 200 and state(s, "full") == "unloaded", "unloading what is loading")
    for body, status in (({"model": "other"}, 404), ({}, 400), ({"model": 5}, 400), ("{", 400)):
        r = s.json("POST", "/models/load", body)
        check(r[0] == status and r[1]["error"]["message"], f"{status}: {r[1]['error']['message']}")
    check(s.stop() == 0, "a clean stop")


def only_by_hand():
    s = two("only", switchOnRequest=False)
    status, r = s.chat("x", model="small")
    check(status == 400 and "small is not loaded" in r["error"]["message"] and "full" in r["error"]["message"], "no switch by request", r)
    ask = {"messages": [{"role": "user", "content": "x"}], "model": "small"}
    check(s.json("POST", "/v1/chat/completions?autoload=true", ask)[0] == 200, "but with ?autoload=true")
    check(s.json("POST", "/v1/chat/completions?autoload=false", {**ask, "model": "full"})[0] == 400, "and not with ?autoload=false")
    check(load(s, "full", wait=True)[0] == 200 and s.chat("x", model="full")[0] == 200, "load switches")
    check(not s.get("/props")["models_autoload"], "/props says so")
    check(s.stop() == 0, "a clean stop")
    s = two("strict", unknownModel="error")
    status, r = s.chat("x", model="gpt-9")
    check(status == 404 and "gpt-9" in r["error"]["message"], "unknown names as an error", r)
    status, r = s.json("POST", "/v1/messages", {**ask, "model": "gpt-9"})
    check(status == 404 and r["error"]["type"] == "not_found_error", "the same in Anthropic's form", r)
    s.stop()


def side_by_side():
    s = two("beside", sideBySide=True, full={"roundMs": 5}, small={"roundMs": 5})
    check(state(s, "full") == "loaded" and state(s, "small") == "unloaded", "the default model at the start")
    done = hold(s, "full")
    check(content(s.chat("beside", model="small")) == "beside", "the other model answers while the first one is busy")
    check(state(s, "full") == "loaded" and state(s, "small") == "loaded", "both are loaded")
    check(content(done())[:3] == "x x", "the running request is not disturbed")
    r = at_once(*[lambda i=i: s.chat(f"number {i}", model=("full", "small")[i % 2]) for i in range(16)])
    check(all(content(a) == f"number {i}" for i, a in enumerate(r)), "16 clients of two models at the same moment")
    check(all(x["kernel"]["name"] in ("fake", "fake-full") and x["loaded_at"] for x in s.get("/api/models")["models"]), "still both")
    check(unload(s, "full", wait=True)[0] == 200 and state(s, "small") == "loaded", "each is unloaded by itself")
    check(s.stop() == 0, "a clean stop")


def failures():
    s = two("fail", full={"loadFail": "the disk is on fire"}, defaultModel="small")
    status, r = s.chat("x", model="full")
    check(status == 503 and "the disk is on fire" in r["error"]["message"], "a request for a model that cannot be loaded", r)
    r = s.get("/v1/models")["data"][0]
    check(r["status"] == {"value": "unloaded", "failed": True}, "the list says so", r)
    check(s.get("/api/models")["models"][0]["error"] == "the disk is on fire", "/api/models has the reason")
    check(content(s.chat("still here")) == "still here", "the other one goes on")
    status, r = load(s, "full", wait=True)
    check(status == 503 and "fire" in r["error"]["message"], "load with wait=1 tells it", r)
    st = s.chat_stream("x", model="full")
    check(st.status == 503, "a stream that has not begun gets an HTTP error", st.status)
    s.stop()

    s = two("hang")
    status, r = s.chat("!hang")
    check(status == 500 and r["error"]["message"], "a round that never ends", r)
    status, r = s.chat("x")
    check(status == 503 and "unload" in r["error"]["message"], "then the model must be unloaded", r)
    check(s.json("GET", "/health")[0] == 503, "/health says so")
    check(unload(s, "full", wait=True)[0] == 200 and content(s.chat("again")) == "again", "and works again")
    check(s.stop() == 0, "a clean stop")


def unload_at_start():
    """A model unloaded by hand while the server starts with it: no reason to end."""
    s = Server("--model", FULL, "--load-ms", "1500", ready="listening on ")
    soon(lambda: s.json("GET", "/health")[1].get("loading"))
    status, r = unload(s, "fake-full", wait=True)
    check(status == 200 and content(s.chat("here")) == "here", "a server lives on when its model is unloaded during the start", r)
    check(s.stop() == 0, "a clean stop")


def patience():
    """A stream hears something while its model is loaded. The server waits ten seconds before it says something."""
    s = two("patience", full={"loadMs": 11000}, defaultModel="small")
    st = s.chat_stream("hello", model="full")
    check(st.comments and st.text() == "hello" and st.reason() == "stop", "a stream is kept alive while the model loads", st.comments)
    s.stop()


def store():
    with tempfile.TemporaryDirectory() as folder:
        path = settings_file(home.name, [{"name": "a/b", "dir": str(FULL)}, {"name": "c", "dir": str(FULL)}])
        s = Server("--settings", path, store=folder)
        s.chat("x", model="c"), s.chat("x", model="a/b")
        starts = s.get("/metrics")["engine"]["extras"]["starts"]
        s.stop()
        names = sorted(p.name for p in pathlib.Path(folder).iterdir())
        check(len(names) == 2 and names[0].startswith("a_b-") and names[1] == "c" and starts == 2, "each model keeps its conversations in a folder of its own", (names, starts))


at_once(the_list, by_request, side_by_side, by_hand, only_by_hand, failures, unload_at_start, patience, store)
home.cleanup()
finish()
