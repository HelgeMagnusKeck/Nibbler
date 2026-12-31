# Tests

```
python tests/run.py [build/main/bin]
```

runs everything below at the same time, in under a minute and without a GPU. Each test is a program of its own that
prints what it checked and ends with 0 or 1.

| Program | Checks |
| --- | --- |
| `serve_tests.py` | the server program as a client sees it: the command line, settings files, routes, streams, refusals, many requests at once, a client that goes away, stopping in the middle of a reply |
| `reply_tests.py` | what a reply can have, in every API: thinking and its limits, tool calls, stop strings, structured output, probabilities, pictures, the cache; with a kernel that has every ability, and with one that has none |
| `switch_tests.py` | several models: the list, loading and unloading, turns, failures |
| `access_tests.py` | keys, host names, web pages; what the status routes tell while a request runs |
| `border_tests` | the kernel interface: every field in both directions through a real kernel file, each with a value of its own; kernel files that must be refused (another version, an incomplete table, no kernel at all) |
| `fake_tests` | the full fake kernel through its file: every ability on and off, many requests at once, cancelling, opening it again, two kernels in one process |
| `table_tests` | the table of models: turns, leases, failed loads, memory that is missing |
| `http_tests` | the HTTP server over real sockets: limits, broken requests, disconnects, timeouts, shutdown |
| `translate_tests`, `writer_tests` | requests of each API as chat requests, replies in the form of each API |
| `tools_tests`, `stops_tests` | what a request says about tools; stop strings in text cut anywhere |
| `gbnf_tests`, `schema_tests`, `call_grammar_tests`, `grammar_cross_tests`, `structured_tests` | grammars against a second, simple implementation; JSON schemas and tool calls against a checker, in three forms of calls; what a request's fields lead to |
| `media_tests`, `fetch_tests` | pictures and videos in every shape a request can have, decoding (with ffmpeg if it is there); downloads, and the addresses they must not go to |
| `watch_tests` | the monitor, the agents, the totals |
| `install_tests.py` | the package and the installer of this system: a first installation, updates, downloads that break off or arrive damaged, model folders of the user's own, earlier settings, start and stop, removal; which graphics cards the computer has; the list of kernels and what is wrong with one, kernels that are fetched, updated, added and removed. A web server of its own stands in for Hugging Face and the kernels' releases, stand-ins (`tests/installer/kernel.cpp`) for the real kernels |
| `kernel_list_tests.py` | `kernels.json` is well-formed; how a release gets onto the list, and what is refused there |
| `json_tests` | the JSON library: conformance, comparison with Python, random and damaged input. `json_tests speed` measures it |
| `text_tests`, `base_tests` | byte-pair merging against the plain algorithm, UTF-8 repair; clocks, ids, cutting text |

`python tests/text_rules.py` checks what is written rather than what runs: that `server/` and `sdk/` name no model, that
comments and documents tell what holds now, that public headers explain every declaration, that links lead somewhere.

The tests need the kernels `fake` and `fake_full`; `build.cmd main kernels=fake+fake_full` builds only these.
What the fake kernels do is told to them in the user's message: `kernels/fake_full/README.md` has the list.

A field added to the interface gets a value in `tests/border/values.h` or the mirror kernel, so that losing it shows.

`nvidia_tests` checks `sdk/nvidia` on a real GPU: starting the device, memory, graphs, the wait for the end of a round and its
time-out. It is not part of `run.py`.

Two programs run the server with real models and need their files. `tests/server/switching.py` asks several models in turn,
one loaded at a time: how long a switch takes, whether the texts stay the same, whether the memory comes back.
`tests/server/together.py` has two loaded side by side: the same texts, and what they cost each other when both work.

Tests of a model live with its kernel and need its files and a GPU. Only one program at a time may use the GPU.
