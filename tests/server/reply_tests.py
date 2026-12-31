"""reply_tests.py - everything a reply can have, in every API: thinking and its limits, tool calls and who demands them,
stop strings, structured output, probabilities, pictures, the conversation cache. The full fake kernel, once with all its
abilities and once with none, where the server has to do it or to say no. No GPU.

usage: python reply_tests.py <folder with nibbler and kernels/>
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from support import *


def tool(name, strict=False, **properties):
    schema = {"type": "object", "properties": {k: {"type": v} for k, v in properties.items()},
              "required": list(properties), "additionalProperties": False}
    f = {"name": name, "description": f"does {name}", "parameters": schema}
    return {"type": "function", "function": {**f, "strict": True} if strict else f}


ADD, READ = tool("add", a="integer", b="integer"), tool("read", path="string")


def message(answer):
    return answer[1]["choices"][0]["message"] if answer[0] == 200 else {"content": answer}


def calls(answer):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in message(answer).get("tool_calls") or []]


def reason(answer):
    return answer[1]["choices"][0]["finish_reason"] if answer[0] == 200 else answer


def asked(s, **more):
    """The request as the engine got it."""
    return json.loads(content(s.chat("!request", **more)))


def fields(s):
    r = asked(s)
    check((r["temperature"], r["top_p"], r["top_k"]) == (0.75, 0.875, 40), "the model's own sampling when the request has none", r)
    check(asked(s)["seed"] != r["seed"], "a new seed for every request")
    r = asked(s, temperature=0, top_p=0.5, top_k=-1, min_p=0.25, presence_penalty=1, frequency_penalty=-1, repetition_penalty=1.5,
              seed=7, max_tokens=700, cache_salt="me", cache_prompt=False)
    check((r["temperature"], r["top_p"], r["top_k"], r["min_p"], r["seed"], r["max_tokens"], r["cache_salt"], r["cache"])
          == (0, 0.5, 0, 0.25, 7, 700, "me", False), "the request's own", r)
    ask = {"messages": [{"role": "user", "content": "!request"}]}

    def watched(**more):
        return json.loads(s.stream("/v1/chat/completions", {**ask, **more}).text())["watched"]
    check(watched() and not asked(s)["watched"], "a stream is watched, an answer in one piece is not")
    check(not watched(tools=[ADD]) and watched(tools=[ADD], service_tier="priority") and not watched(service_tier="flex"),
          "nor is an agent, unless the request says")


def thinking(s, own):
    """`own`: the engine ends the thinking itself."""
    who = "the engine" if own else "the server"
    a = s.chat("!think I see.\n!say done", reasoning_effort="low")
    check(message(a)["reasoning_content"] == "I see." and content(a) == "done", "a thinking and an answer", a)
    a = s.chat("!think-long 500\n!say done", reasoning_effort="low", reasoning_budget_tokens=20)
    m = message(a)
    check(m["content"] == "done" and m["reasoning_content"].endswith("I have thought enough.")
          and len(m["reasoning_content"]) < 400, f"{who} ends a long thinking", a)
    n = a[1]["usage"]["completion_tokens"]
    check(20 < n < 60, "and counts what was written", n)
    a = s.chat("!think-long 5000\n!say done", reasoning_effort="low", max_tokens=100)
    check(content(a) == "done" and reason(a) == "stop", "a part of the reply is kept for the answer", a)
    a = s.chat("!think-long 5000\n!say done", reasoning_effort="low", max_tokens=100, reasoning_budget_tokens=0)
    check(reason(a) == "length" and not content(a), "unless the request wants no limit", a)
    a = s.chat("!think-repeat x 600\n!say done", reasoning_effort="low")
    check(content(a) == "done" and 200 < message(a)["reasoning_content"].count("x") < 300, f"{who} ends one that goes in circles", a)
    st = s.chat_stream("!think-long 500\n!say done", reasoning_effort="low", reasoning_budget_tokens=20)
    check(st.text() == "done" and "enough" in st.text("reasoning_content") and st.reason() == "stop", "the same as a stream", st.events[-3:])
    a = s.chat("!think I see [end] nothing\n!say done", reasoning_effort="low", tools=[tool("f", own, a="integer")], tool_choice="required")
    check(a[1]["choices"][0]["message"].get("tool_calls"), "a turn that ends inside the thinking: the demanded call comes all the same", a)
    a = s.chat("!think-long 5000\n!say done", reasoning_effort="low", max_tokens=32)
    check(content(a) == "done", "a limit without room for the wrap-up", a)
    a = s.chat("!think I see.\n!say done", reasoning_effort="low", max_tokens=3)
    check(reason(a) == "length", "a reply that ends inside the thinking", a)


def tools(s):
    for think in ("none", "low"):
        ask = {"tools": [ADD, READ], "reasoning_effort": think}
        how = "after thinking" if think == "low" else "without thinking"
        a = s.chat('!call add {"a": 1, "b": 2}', **ask)
        check(calls(a) == [("add", {"a": 1, "b": 2})] and reason(a) == "tool_calls" and not message(a)["content"], f"a call {how}", a)
        check(message(a)["tool_calls"][0]["id"].startswith("call_"), "its id")
        a = s.chat('!say Two:\n!call add {"a": 1, "b": 2}\n!call read {"path": "x"}', **ask)
        check(len(calls(a)) == 2 and "Two:" in content(a), "two calls behind a text", a)
        a = s.chat('!call add {"a": 1, "b": 2}\n!call read {"path": "x"}', parallel_tool_calls=False, **ask)
        check([c[0] for c in calls(a)] == ["add"] and reason(a) == "tool_calls", "one with parallel_tool_calls false", a)
        a = s.chat('!call read {"path": "x"}\n!call add {"a": 1, "b": 2}', tool_choice={"type": "function", "function": {"name": "read"}}, **ask)
        check(calls(a) == [("read", {"path": "x"})] and reason(a) == "tool_calls", "a tool the request names", a)
        a = s.chat('!call read {"path": "x"}', tool_choice="required", **ask)
        check(calls(a) == [("read", {"path": "x"})], "a call the request demands", a)
        st = s.chat_stream('!call read {"path": "x"}', tool_choice="required", **ask)
        check([(n, json.loads(x)) for n, x in st.calls()] == [("read", {"path": "x"})] and st.reason() == "tool_calls",
              "the same as a stream", st.events)
        # The model opens a call and goes on with something else: the server writes what must stand there.
        a = s.chat('!raw [call]name=add[args]{"a": 1, "b": 2}[/call]', **ask)
        check(a[0] == 200, "a call that begins wrongly", a)
    a = s.chat("!prompt", tools=[ADD]), s.chat("!prompt", tools=[ADD], tool_choice="none")
    check("does add" in str(content(a[0])) and "does add" not in str(content(a[1])), "tool_choice none: the model sees no tools", a)
    a = s.chat("!call add " + json.dumps({"a": 1, "b": int("9" * 60)}), tools=[ADD], max_tokens=12)
    check(reason(a) == "length" and not calls(a), "a call the limit cuts off is no call", a)
    r = s.json("POST", "/v1/messages", {"max_tokens": 200, "messages": [{"role": "user", "content": '!call add {"a": 1, "b": 2}'}],
                                        "tools": [{"name": "add", "input_schema": ADD["function"]["parameters"]}]})[1]
    check(r["stop_reason"] == "tool_use" and r["content"][-1]["input"] == {"a": 1, "b": 2}, "a call in Messages", r)
    r = s.json("POST", "/v1/responses", {"input": '!call add {"a": 1, "b": 2}',
                                         "tools": [{"type": "function", "name": "add", "parameters": ADD["function"]["parameters"]}]})[1]
    c = [x for x in r["output"] if x["type"] == "function_call"]
    check(len(c) == 1 and json.loads(c[0]["arguments"]) == {"a": 1, "b": 2}, "a call in Responses", r)
    st = s.stream("/v1/messages", {"max_tokens": 200, "messages": [{"role": "user", "content": "one two"}]})
    names = [n for n, _ in st.events]
    check(names[0] == "message_start" and names[-1] == "message_stop" and "content_block_delta" in names, "a Messages stream", names)
    st = s.stream("/v1/responses", {"input": "one two"})
    names = [n for n, _ in st.events]
    check(names[0] == "response.created" and names[-1] == "response.completed", "a Responses stream", names)


def stops(s):
    a = s.chat("one two three four", stop=" three")
    check(content(a) == "one two" and reason(a) == "stop", "a stop string", a)
    a = s.chat("one two three four", stop=["our", "hre"])
    check(content(a) == "one two t", "the first of two that comes", a)
    st = s.chat_stream("one two three four", stop=[" three"])
    check(st.text() == "one two" and st.reason() == "stop", "in a stream nothing of it goes out", st.text())
    check(content(s.chat("one two", stop="twox")) == "one two", "the beginning of one at the end stays")
    r = s.json("POST", "/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": "one two three"}],
                                        "stop_sequences": [" two"]})[1]
    check(r["stop_reason"] == "stop_sequence" and r["stop_sequence"] == " two" and r["content"][0]["text"] == "one", "in Messages", r)
    a = s.json("POST", "/v1/completions", {"prompt": "one two three", "stop": " three"})
    check(a[1]["choices"][0]["text"] == "one two", "in a text completion", a)


SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}, "s": {"type": "string"}}, "required": ["n", "s"],
          "additionalProperties": False}
FORMAT = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA, "strict": True}}


def structured(s):
    for think in ("none", "low"):
        a = s.chat('!say {"n": 5, "s": "five"}', response_format=FORMAT, reasoning_effort=think)
        check(json.loads(content(a)) == {"n": 5, "s": "five"}, f"a reply that fits its schema (thinking {think})", a)
        a = s.chat("!junk\n!say nothing like it", response_format=FORMAT, reasoning_effort=think)
        got = json.loads(content(a))
        check(set(got) == {"n", "s"} and isinstance(got["n"], int), "one that would not is held to it", a)
        a = s.chat('!call add {"a": "one", "c": 2}', tools=[tool("add", True, a="integer", b="integer"), READ], reasoning_effort=think)
        c = calls(a)
        check(len(c) == 1 and set(c[0][1]) == {"a", "b"} and all(isinstance(v, int) for v in c[0][1].values()), "a strict tool", a)
        a = s.chat("!say no call", tools=[tool("add", True, a="integer", b="integer")], tool_choice="required", reasoning_effort=think)
        check([n for n, _ in calls(a)] == ["add"], "a strict tool that is demanded", a)
    check(isinstance(json.loads(content(s.chat("!junk", response_format={"type": "json_object"}))), dict), "any JSON object")
    r = s.json("POST", "/v1/responses", {"input": "!junk", "text": {"format": {"type": "json_schema", "name": "x", "schema": SCHEMA}}})[1]
    check(set(json.loads(r["output"][-1]["content"][0]["text"])) == {"n", "s"}, "in Responses", r)
    status, r = s.chat("x", response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "wrong"}}})
    check(status == 400 and r["error"]["param"] == "response_format", f"a schema that is wrong: {r['error']['message'][:90]}", r)
    g = s.get("/metrics")["server"]["grammars"]
    s.chat("!junk", response_format=FORMAT)
    check(s.get("/metrics")["server"]["grammars"]["compiles"] == g["compiles"], "a grammar is compiled once", g)


def probabilities(s):
    a = s.chat("one two", logprobs=True, top_logprobs=2)
    entries = a[1]["choices"][0]["logprobs"]["content"]
    check("".join(e["token"] for e in entries) == "one two" and all(len(e["top_logprobs"]) == 2 for e in entries), "logprobs", a)
    st = s.chat_stream("one two", logprobs=True)
    got = [e["token"] for c in st.chunks() if c["choices"] for e in ((c["choices"][0].get("logprobs") or {}).get("content") or [])]
    check("".join(got) == "one two", "in a stream", st.events)


def pictures(s):
    red, blue = png(64, 48, (255, 0, 0)), png(20, 20, (0, 0, 255))
    parts = [{"type": "text", "text": "!describe"}, {"type": "image_url", "image_url": {"url": red}},
             {"type": "image_url", "image_url": {"url": blue}}]
    ask = {"messages": [{"role": "user", "content": parts}]}
    a = s.json("POST", "/v1/chat/completions", ask)
    check("64x48 #ff0000" in str(content(a)) and "20x20 #0000ff" in str(content(a)), "two pictures", a)
    r = s.json("POST", "/v1/messages", {"max_tokens": 200, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "!describe"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": red.split(",")[1]}}]}]})[1]
    check("64x48 #ff0000" in r["content"][-1]["text"], "one in Messages", r)
    parts[1]["image_url"]["url"] = png(13, 5, (1, 2, 3))
    status, r = s.json("POST", "/v1/chat/completions", ask)
    check(status == 503, f"no memory for a picture now: {r['error']['message'][:80]}", r)
    parts[1]["image_url"]["url"] = "data:image/png;base64,AAAA"
    status, r = s.json("POST", "/v1/chat/completions", ask)
    check(status == 400 and "image" in r["error"]["message"], f"one that is broken: {r['error']['message'][:80]}", r)
    kept = s.get("/api/monitor?id=" + next(x["id"] for x in s.get("/api/monitor")["requests"]))
    check(len(json.dumps(kept)) < 20000, "the monitor keeps no pictures")


def cache(s):
    text = "a long text that is sent again " * 20

    def cached(**more):
        return s.chat(text, **more)[1]["usage"]["prompt_tokens_details"]["cached_tokens"]
    check(cached(cache_salt="one") == 0 and cached(cache_salt="one") > 100, "a prompt that is sent again is cached")
    check(cached(cache_salt="two") == 0, "not for another salt")
    check(cached(cache_salt="one", cache_prompt=False) == 0, "nor when the request does not want it")
    st = s.chat_stream("!slow 20\n!say " + text, cache_salt="three", return_progress=True, timings_per_token=True)
    p = [c["prompt_progress"] for c in st.chunks() if "prompt_progress" in c]
    check(p and p[-1]["processed"] == p[-1]["total"] and any("timings" in c for c in st.chunks() if c["choices"] and not c["choices"][0]["finish_reason"]), "progress and timings in a stream", p)
    a = s.chat("one two three four five six", prediction={"type": "content", "content": "one two three four five six"})
    d = a[1]["usage"]["completion_tokens_details"]
    check(d["accepted_prediction_tokens"] > 0, "a predicted text", a)
    a = s.json("POST", "/v1/completions", {"prompt": "one two three four five six", "prediction": {"type": "content", "content": "one two three four five six"}})
    check(a[1]["usage"]["completion_tokens_details"]["accepted_prediction_tokens"] > 0, "a predicted text of a completion", a)
    tools = [ADD, READ]
    s.chat(text, tools=tools, cache_salt="t")
    check(cached(tools=tools[::-1], cache_salt="t") > 100, "the same tools in another order")


def rest(s):
    a = s.chat("!say begun\n!fail")
    check(a[0] == 500 and a[1]["error"]["type"] == "server_error", "a reply that fails", a)
    st = s.chat_stream("!say begun\n!fail")
    check(st.status == 200 and "error" in st.events[-1][1] or "error" in st.events[-2][1], "in a stream that has begun", st.events[-2:])
    a = s.json("POST", "/v1/completions", {"prompt": s.json("POST", "/tokenize", {"content": "one two"})[1]["tokens"]})
    check(a[1]["choices"][0]["text"] == "one two" and a[1]["choices"][0]["finish_reason"] == "stop", "a completion of tokens", a)
    r = at_once(*[lambda i=i: s.chat(f"!think-long {i * 9}\n!say number {i}", reasoning_effort="low", reasoning_budget_tokens=40)
                  for i in range(1, 17)])
    check(all(content(a) == f"number {i}" for i, a in enumerate(r, 1)), "16 at once", r)


def can():
    s = Server("--model", FULL)
    fields(s), thinking(s, True), tools(s), stops(s), structured(s), probabilities(s), pictures(s), cache(s), rest(s)
    check(asked(s, max_tokens=1000, reasoning_effort="low")["think_budget"] in range(450, 500), "the engine gets the thinking's limit")
    check(s.stop() == 0, "a clean stop")
    s = Server("--model", FULL, "--answer-room", "0", "--thinking-loop", "0")
    r = asked(s, max_tokens=1000, reasoning_effort="low")
    check((r["think_budget"], r["think_loop"]) == (0, 0), "limits that are switched off", r)
    s.stop()


def opens():
    """A model that opens its thinking itself or not at all."""
    for more in ((), ("--without", "ends_thinking,one_call")):
        s = Server("--model", FULL, "--opens-thinking", *more)
        thinking(s, not more), tools(s), structured(s)
        a = s.chat("!say done", reasoning_effort="low")
        check(content(a) == "done" and not message(a).get("reasoning_content")
              and "completion_tokens_details" not in a[1]["usage"], "a reply without a thinking", a)
        a = s.chat("!think ha\n!say done", reasoning_effort="low", logprobs=True)
        check(a[1]["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3, "the tokens around a thinking count with it", a)
        shown = [t["token"] for t in a[1]["choices"][0]["logprobs"]["content"]]
        check("[think]" not in shown and "[/think]" not in shown, "but have no probability", shown)
        for command, names in (("!call add {}", ["add"]), ("!think I see.\n!call add {}", ["add"]), ("!say no call", ["add"])):
            a = s.chat(command, reasoning_effort="low", tools=[ADD, READ], tool_choice="required")
            check([c[0] for c in calls(a)] == names, "a call the request demands, with a thinking before it or without", a)
        check(s.stop() == 0, "a clean stop")
    a, b = Server("--model", FULL), Server("--model", FULL, "--opens-thinking")
    limits = [asked(x, max_tokens=1000, reasoning_effort="low")["think_budget"] for x in (a, b)]
    check(limits[0] == limits[1] + 1, "the token that opens it is no thinking", limits)
    a.stop(), b.stop()


def cannot():
    s = Server("--model", FULL, "--without", "ends_thinking,one_call,grammar")
    thinking(s, False), tools(s), stops(s)
    a = s.chat("x", tools=[tool("add", True, a="integer")])
    check(a[0] == 400 and "tools[0]" in a[1]["error"]["message"], "without grammars no strict tool", a)
    check(s.stop() == 0, "a clean stop")
    s = Server("--model", FULL, "--without", "all")
    stops(s)
    ask = [{"type": "image_url", "image_url": {"url": png(4, 4, (1, 2, 3))}}]
    for more, word in (({"logprobs": True}, "logprobs"), ({"response_format": FORMAT}, "response_format"),
                       ({"tools": [tool("add", True, a="integer")]}, "tools"),
                       ({"messages": [{"role": "user", "content": ask}]}, "picture")):
        status, r = s.json("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], **more})
        check(status == 400 and word in r["error"]["message"], f"refused: {r['error']['message'][:90]}", r)
    check(s.get("/v1/models")["data"][0]["architecture"]["input_modalities"] == ["text"], "the list says so")
    check(s.stop() == 0, "a clean stop")


at_once(can, cannot, opens)
finish()
