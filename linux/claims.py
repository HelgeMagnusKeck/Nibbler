# Functional checks of the README's feature claims against a running server: OpenAI Chat Completions with a tool call
# and thinking, Completions, Responses, Anthropic Messages (text, tool use, count_tokens), a picture by data URL,
# streaming. Prints one line per check, PASS or FAIL. Usage: python3 -I linux/claims.py [base url, default
# http://127.0.0.1:8085]
import base64, json, struct, sys, urllib.request, zlib

B = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8085"
M = "qwen4-35b-a3b-nibbler"
results = []


def post(path, body, headers=None, raw=False):
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(B + path, json.dumps(body).encode(), h)
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read().decode()
    return data if raw else json.loads(data)


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"{type(e).__name__}: {e}"
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {str(detail)[:160]}")


def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def chat_plain():
    r = post("/v1/chat/completions", {"model": M, "messages": [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
                                      "max_tokens": 400, "temperature": 0})
    t = r["choices"][0]["message"]["content"]
    return "391" in t, t.strip()


def chat_tool():
    r = post("/v1/chat/completions", {"model": M, "tools": [WEATHER], "max_tokens": 600, "temperature": 0,
                                      "messages": [{"role": "user", "content": "What's the weather in Bergen?"}]})
    tc = r["choices"][0]["message"].get("tool_calls") or []
    ok = bool(tc) and tc[0]["function"]["name"] == "get_weather" and "Bergen" in tc[0]["function"]["arguments"]
    return ok, json.dumps(tc)[:150]


def chat_think():
    r = post("/v1/chat/completions", {"model": M, "max_tokens": 3000, "temperature": 0, "reasoning_effort": "low",
                                      "messages": [{"role": "user", "content": "A train leaves at 09:40 and arrives at 13:05. How many minutes is the trip? Answer with the number."}]})
    m = r["choices"][0]["message"]
    return "205" in (m.get("content") or ""), f"content={m.get('content')!r} reasoning={len(m.get('reasoning_content') or '')} chars"


def completions():
    r = post("/v1/completions", {"model": M, "prompt": "The capital of Norway is", "max_tokens": 8, "temperature": 0})
    t = r["choices"][0]["text"]
    return "Oslo" in t, t


def responses():
    r = post("/v1/responses", {"model": M, "input": "Name the largest planet in the solar system. One word.", "max_output_tokens": 400})
    t = json.dumps(r.get("output", []))
    return "Jupiter" in t, r.get("output_text") or t[:150]


def messages():
    r = post("/v1/messages", {"model": M, "max_tokens": 300, "messages": [{"role": "user", "content": "Say the word 'banana' and nothing else."}]},
             {"anthropic-version": "2023-06-01", "x-api-key": "none"})
    t = "".join(c.get("text", "") for c in r["content"])
    return "banana" in t.lower() and r.get("type") == "message", t


def messages_tool():
    tool = {"name": "get_weather", "description": "Current weather for a city",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
    r = post("/v1/messages", {"model": M, "max_tokens": 600, "tools": [tool],
                              "messages": [{"role": "user", "content": "What's the weather in Trondheim?"}]},
             {"anthropic-version": "2023-06-01"})
    tu = [c for c in r["content"] if c["type"] == "tool_use"]
    return bool(tu) and tu[0]["input"].get("city", "").startswith("Trondheim") and r["stop_reason"] == "tool_use", json.dumps(tu)[:150]


def count_tokens():
    r = post("/v1/messages/count_tokens", {"model": M, "messages": [{"role": "user", "content": "Hello there"}]},
             {"anthropic-version": "2023-06-01"})
    return isinstance(r.get("input_tokens"), int) and r["input_tokens"] > 0, r


def picture():
    url = "data:image/png;base64," + base64.b64encode(png(64, 64, (220, 20, 20))).decode()
    r = post("/v1/chat/completions", {"model": M, "max_tokens": 300, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What colour is this picture? One word."}]}]})
    t = r["choices"][0]["message"]["content"]
    return "red" in t.lower(), t.strip()


def stream():
    data = post("/v1/chat/completions", {"model": M, "stream": True, "max_tokens": 50, "temperature": 0,
                                         "messages": [{"role": "user", "content": "Count from 1 to 5."}]}, raw=True)
    chunks = [l for l in data.splitlines() if l.startswith("data: ")]
    return len(chunks) > 3 and chunks[-1] == "data: [DONE]", f"{len(chunks)} SSE chunks"


for n, f in [("chat completions", chat_plain), ("tool call (OpenAI)", chat_tool), ("thinking", chat_think),
             ("completions", completions), ("responses", responses), ("Anthropic messages", messages),
             ("Anthropic tool use", messages_tool), ("Anthropic count_tokens", count_tokens),
             ("picture (data URL)", picture), ("streaming", stream)]:
    check(n, f)
print(f"{sum(results)}/{len(results)} passed")
