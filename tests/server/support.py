"""support.py - what the server's tests share: starting the server program, talking to it as a client does, and counting
checks. A test program begins with

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from support import *
"""
import atexit, base64, http.client, json, os, pathlib, signal, struct, subprocess, sys, tempfile, threading, time, traceback, zlib

BIN = pathlib.Path(sys.argv[1]).resolve()
EXE = BIN / ("nibbler.exe" if os.name == "nt" else "nibbler")
KERNELS = pathlib.Path(__file__).resolve().parents[2] / "kernels"
FAKE, FULL = KERNELS / "fake" / "model", KERNELS / "fake_full" / "model"
_failed = 0


def check(ok, what, got=None):
    global _failed
    ok = bool(ok)
    print("ok     " if ok else "FAILED ", what, "" if ok or got is None else f"  got: {str(got)[:600]}", flush=True)
    _failed += not ok


def finish():
    print(f"{_failed} checks FAILED" if _failed else "all checks passed")
    sys.exit(1 if _failed else 0)


def run(*args):
    """The program with these arguments until it ends by itself: exit code, stdout, stderr."""
    r = subprocess.run([EXE, *map(str, args)], capture_output=True, encoding="utf-8", timeout=30)
    return r.returncode, r.stdout, r.stderr


def soon(condition, seconds=5):
    """Whether it becomes true in time."""
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


class Stream:
    """An answer as server-sent events: `events` are (event name, data) pairs, data parsed where it is JSON."""

    def __init__(self, response):
        self.status, self.headers = response.status, response.headers
        self.comments, self.events = [], []
        name = None
        for line in response:
            line = line.decode().rstrip("\n").rstrip("\r")
            if line.startswith(":"):
                self.comments.append(line)
            elif line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
                self.events.append((name, data if data == "[DONE]" else json.loads(data)))
                name = None

    def chunks(self):
        return [d for _, d in self.events if d != "[DONE]"]

    def deltas(self):
        return [c["choices"][0]["delta"] for c in self.chunks() if c.get("choices")]

    def text(self, field="content"):
        return "".join(d.get(field) or "" for d in self.deltas())

    def calls(self):
        calls = {}
        for d in self.deltas():
            for c in d.get("tool_calls", []):
                f = c["function"]
                if "name" in f:
                    calls[c["index"]] = [f["name"], ""]
                calls[c["index"]][1] += f.get("arguments", "")
        return [tuple(calls[i]) for i in sorted(calls)]

    def reason(self):
        reasons = [c["choices"][0]["finish_reason"] for c in self.chunks() if c.get("choices")]
        return reasons[-1] if reasons else None


class Server:
    """The program with these arguments; without --model or --settings it serves the small fake."""

    def __init__(self, *args, store=None, ready=" is ready on "):
        args = [str(a) for a in args]
        if "--model" not in args and "--settings" not in args:
            args = ["--model", str(FAKE), *args]
        self.folder = tempfile.TemporaryDirectory(prefix="nibbler-test-") if store is None else None
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.process = subprocess.Popen([EXE, "--port", "0", "--store", store or self.folder.name, *args],
                                        stderr=subprocess.PIPE, encoding="utf-8", creationflags=flags)
        atexit.register(self.process.kill)   # also when a test ends with an exception
        self.log, self.port = [], None
        for line in self.process.stderr:
            self.log.append(line)
            if "listening on " in line:
                self.port = int(line.strip().rsplit(":", 1)[1])
            if ready in line:
                break
        else:
            raise SystemExit("the server did not start: " + "".join(self.log))
        threading.Thread(target=lambda: self.log.extend(self.process.stderr), daemon=True).start()

    def request(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        if isinstance(body, dict):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode()
        c.request(method, path, body, {"Content-Type": "application/json", **(headers or {})})
        return c, c.getresponse()

    def json(self, method, path, body=None, headers=None):
        """Status and body."""
        c, r = self.request(method, path, body, headers)
        data = r.read()
        c.close()
        return r.status, json.loads(data) if data else None

    def get(self, path):
        return self.json("GET", path)[1]

    def stream(self, path, body, headers=None):
        c, r = self.request("POST", path, {**body, "stream": True}, headers)
        s = Stream(r)
        c.close()
        return s

    def chat(self, text, **more):
        return self.json("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": text}], **more})

    def chat_stream(self, text, **more):
        return self.stream("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], **more})

    def stop(self):
        """Asks for the clean stop and returns the exit code."""
        if os.name == "nt":
            import ctypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.OpenEventW.restype = ctypes.c_void_p
            k.SetEvent.argtypes = k.CloseHandle.argtypes = [ctypes.c_void_p]
            h = k.OpenEventW(2, False, f"Local\\nibbler-stop-{self.process.pid}")
            k.SetEvent(h), k.CloseHandle(h)
        else:
            self.process.send_signal(signal.SIGTERM)
        code = self.process.wait(30)
        if self.folder:
            self.folder.cleanup()
        return code


def settings_file(folder, models, **more):
    """Writes a settings file and returns its path."""
    path = pathlib.Path(folder) / "settings.json"
    path.write_text(json.dumps({"models": models, **more}), encoding="utf-8")
    return path


def content(answer):
    """The text of a chat completion's (status, body)."""
    return answer[1]["choices"][0]["message"]["content"] if answer[0] == 200 else answer


def at_once(*jobs):
    """Runs functions on threads of their own and returns their results. One that raises is a failed check."""
    results = [None] * len(jobs)

    def one(i):
        try:
            results[i] = jobs[i]()
        except Exception:
            check(False, f"{jobs[i].__name__} ran to its end", traceback.format_exc()[-600:])
    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(jobs))]
    [t.start() for t in threads], [t.join() for t in threads]
    return results


def png(width, height, colour):
    """A picture of one colour as a data: URL."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + bytes(colour) * width) * height
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(data).decode()
