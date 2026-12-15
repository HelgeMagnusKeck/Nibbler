<p align="center">
  <img src="docs/readme/banner.svg" alt="Nibbler: a brain with a Pac-Man mouth next to the word NIBBLER" width="100%">
</p>

<p align="center"><b>A from-scratch C++/CUDA inference server for one model on one machine, built for speed.</b></p>

<p align="center">
  <img src="docs/readme/stats.svg" alt="832 tok/s rewriting a file, 544 tok/s editing a file, 257 tok/s writing new code, 589 tok/s with 8 requests at once, 6,232 tok/s reading a 32K prompt, 272 tok/s average of 15 writing tests" width="100%">
</p>

> **New in 0.3: the model view.** `GET /api/routes` hands out the 8 routed experts each token went through in every
> one of the 40 layers, and the **[Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App)** draws them live: a
> 40 x 256 grid of the experts, the path of each token through it, and a column order per layer that it learns from
> what it sees. Recording them costs no measurable speed. The dashboard is flat and dark now, with the new brain mark,
> and its reading speed is taken over the reading's own time, not over the time between two polls.
>
> **New in 0.2: pictures and video.** Nibbler reads images in all three chat APIs, fetches pictures by link, and
> comes with a Windows app, the **[Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App)**, that installs,
> starts and configures the server. What images cost is under [What image support costs](#what-image-support-costs).

Nibbler serves **Qwen4-35B-A3B** (the 4-bit NVFP4 checkpoint) with the **DFlash 2** drafter, and nothing else. It
is built for **one machine**: the Surface Laptop Ultra with the NVIDIA N1X (Blackwell GPU, sm_121a, 48 SMs,
128 GB LPDDR5X that the GPU and Windows share). It has no portability layer, no fallbacks and no "if the GPU
supports" branches. Every kernel is written for this chip, and every trick is kept only if a measurement on this
machine says it pays.

The server is **our own code** where the speed is: about 46,000 lines of C++23 and CUDA, built on the C++ standard
library, the Win32 API and the CUDA runtime, with no Python. Every GPU kernel is our own, the vision tower's
included. The one library by others in the server is stb_image, which decodes pictures (see [License](#license)).
Other engines (Basalt, Strata, llama.cpp) and the reference PyTorch model were read to understand the model, never
copied.

A [*nibble*](https://en.wikipedia.org/wiki/Nibble) is 4 bits, half a byte. Nibbler eats them at memory speed.

## Features

- **Fast on a laptop:** 230-260 tok/s writing new code, 520-830 tok/s rewriting or editing a file, about 6,000 tok/s
  reading a prompt ([Speed](#speed)).
- **Speculative decoding, chosen every round:** the DFlash 2 drafter guesses 7 tokens, or prompt lookup up to 31 when
  the answer copies the prompt. Sampled requests use speculative sampling.
- **Several requests at once:** 8 slots by default (up to 32), 589 tok/s in total with 8.
- **192K context** by default (`ctx` in `settings.json`).
- **Conversation cache:** an agent sends its whole conversation with every request; Nibbler reads only the new
  tokens, for several conversations at once.
- **Thinking under control:** reasoning effort `off`, `low`, `high` or `xhigh`, thinking budgets, and a thinking that
  runs too long or in a loop is wrapped up so the model still answers.
- **Tool calls,** forced ones too. A client that shuffles its tools between requests keeps its cached prompt.
- **Images and video:** pictures (JPEG, PNG, BMP, GIF and more) in all three chat APIs, video when FFmpeg is on the
  PATH. The model's vision tower reads a 1024 x 1024 picture in about 0.1 s and a 2048 x 2048 one in 0.75 s; a
  picture sent again comes from a cache. Pictures by http(s) link are fetched, also those an agent's own fetch tool
  read as text (Cline's `fetch_web_content`). The engine reads and writes text as fast as without it, but the images'
  memory comes out of the conversation cache ([What image support costs](#what-image-support-costs)).
- **Quality checked:** every 4-bit or 8-bit shortcut passes a gate against the full-precision model
  ([How it is measured](#how-it-is-measured)).
- **A dashboard** at `http://127.0.0.1:8085/`: the slots, and what each agent is doing, thinking and calling as it
  streams.
- **A view into the model:** `/api/routes` gives every token's routed experts, 8 of 256 in each of the 40 layers,
  which the Nibbler App shows as they happen.
- **One-click install** on Windows: checks the machine, downloads and verifies the model, resumes broken downloads,
  can start with Windows, and has an uninstaller ([Install](#install)).
- **LAN access** with an API key, if you want it.

### API compatibility

Nibbler speaks the APIs that coding agents use. Point the agent's base URL at `http://127.0.0.1:8085/v1` and use the
model id `qwen4-35b-a3b-nibbler`.

| API | Routes | What works |
| --- | --- | --- |
| OpenAI Chat Completions | `/v1/chat/completions` | streaming, `tools` and `tool_choice`, `reasoning_effort`, stop strings, `logprobs` / `top_logprobs`, `seed`, sampling settings, usage in the stream, `image_url` and `video_url` parts |
| OpenAI Completions | `/v1/completions` | raw prompts, streaming |
| OpenAI Responses | `/v1/responses` | stateless: input items, `input_image`, function and custom tools, `reasoning.effort`, encrypted reasoning; no `previous_response_id` |
| Anthropic Messages | `/v1/messages`, `/v1/messages/count_tokens` | text, `image` (base64 or url source), thinking, `tool_use` and `tool_result` blocks, `tool_choice`, `thinking` with `budget_tokens`, `stop_sequences`, typed stream events |
| llama.cpp server style | `/tokenize`, `/detokenize`, `/apply-template`, `/props`, `/slots`, `/health` | as llama-server and Basalt answer them |
| Models and metrics | `/v1/models`, `/metrics` (JSON) | |
| Nibbler's own | `/api/routes`, `/api/agents`, `/api/monitor` | each token's routed experts per layer (the model view), the agents and the requests as they stream (the dashboard) |

Pictures and videos come inside the request, as `data:` URLs or base64, or by `http://` or `https://` URL. Nibbler
fetches a URL itself: at most 20 MB, about 10 s per wait and 20 s in all, redirects followed, through the system's
proxy settings. It keeps 64 MB of fetched pictures by URL, so an agent that sends its whole conversation every round
does not make it download a picture again, and a link that failed gives the same error for a minute without a new
try. A tool result that holds a picture read as text (an agent's fetch tool
that decodes every download as text, such as Cline's `fetch_web_content`) gets the picture itself after it, and a
note in place of the unreadable bytes. `--no-image-fetch` (settings.json `"imageFetch": false`) turns fetching off:
then URLs are refused and tool results stay as sent. A picture larger than 4.2 megapixels is scaled down
(`--image-max-pixels`), never refused.

**Not supported:** JSON mode and structured output
(`response_format`), `logit_bias`, embeddings, audio and image generation. Requests for them get a clear error, not
a wrong answer.

### What image support costs

Measured on 2026-12-11 on the Surface with a 32 GB GPU share. The server with image support ran against the
text-only server of that day in A B B A order (`batch_probe`, the same model files, the serving precision set):

| Text, no pictures | text only | with images |
| --- | --- | --- |
| writing, 1 request | 186.0 tok/s | 184.5 tok/s |
| writing, 4 at once | 353.9 tok/s | 351.1 tok/s |
| decode round at 4K context, 1 / 6 rows | 11.72 / 17.97 ms | 11.71 / 18.05 ms |
| reading 4K tokens | 5,769 tok/s | 5,899 tok/s |
| reading 32K tokens (median of 8 runs) | 5,854 tok/s | 5,829 tok/s |

The differences, -0.8 % to +2 %, are smaller than the noise. Single 32K reads spread from 5,036 to 6,272 tok/s, and
the GPU drifts about 10 % between sessions.

What costs:
- **Memory.** Pictures take about 1.6 GB of GPU memory: the vision tower 1.1 GB and the picture cache 0.5 GB. It is
  taken before the conversation cache is sized. With a 64 GB share the conversation cache keeps its 16 GB. With
  32 GB the conversation cache gives way: it shrinks below its usual 4 GB until the server fits. Measured on
  2026-12-11 (0.2.1): 3.75 GB, 185,088 tokens for all conversations together instead of 197,376. Long agent
  conversations then drop out of the cache a little sooner, and Nibbler has to read them again in full.
- **Pictures themselves.** The tower takes about 0.1 s for 1024 x 1024 and 0.75 s for 2048 x 2048, on our own
  kernels. NVIDIA's cuBLASLt was 8.6 ms faster at 1024 x 1024 and 10.4 ms at 2048 x 2048 (A B B A), but its 344 MB
  DLL made the download 245 MB instead of 8. A picture's rows then join the prompt like text: 1024 tokens for
  1024 x 1024.
- **In use** on 2026-12-11, the image server first felt slower than usual. The cause was not the image code. Both
  servers had been started with the public W4 file instead of this machine's own, which writes new code about 10 %
  slower; the text-only server was just as slow. With the own W4 file and a 64 GB share, the image server worked
  well in use. Also checked on the real server: a picture inside an Anthropic `tool_result` (a screenshot tool) and
  a short video.

## Requirements

Nibbler has been tested on exactly one machine: the **Surface Laptop Ultra with 128 GB**. Every number on this page
comes from it. Other machines with the same chip may run it too, but none of them has been tried.

| Machine | 128 GB | 64 GB |
| --- | --- | --- |
| Surface Laptop Ultra (NVIDIA RTX Spark N1X) | **tested** | not tested, could work |
| Other RTX Spark (N1X) laptops | not tested | not tested, could work |
| NVIDIA DGX Spark (GB10) | not tested, needs Windows (see below) | - |

**What every machine needs:**
- **Windows 11 on Arm.** Nibbler is a Windows program (Win32 API, MSVC Arm64). The DGX Spark ships with Linux
  (DGX OS), so it would need Windows 11 on Arm first.
- **The N1X or GB10 chip:** the Blackwell GPU with compute capability 12.1 (sm_121a) and 48 SMs. The kernels are
  written for exactly this GPU, with no fallbacks for any other.
- **At least 32 GB of GPU memory.** On these machines the GPU's memory is a share of the main memory, set in
  *NVIDIA app → System → Advanced → GPU memory* (then restart). The server holds about 29 GB of it while it runs.
  A larger share gives the conversation cache more room: 4 GB with a 32 GB share, 16 GB with 64 GB. Images add
  about 1.6 GB (the vision tower 1.1 GB, its picture cache 0.5 GB); `nibbler.exe --no-vision` leaves them out. With
  a 32 GB share the conversation cache makes room for them: it shrinks to 3.7 GB.
- **128 GB of memory** in all, the GPU's share included. Besides its GPU memory the server holds about 23 GB of
  pinned Windows memory for parts of the model and its caches.
- **64 GB may be enough** (not tested): a 32 GB GPU share and the 23 GB of pinned memory leave about 9 GB for Windows
  and everything else. Nibbler checks the free memory at start and says so when it does not fit. The installer checks
  for 128 GB; `Install Nibbler.cmd -MinRamGB 60` lets a 64 GB machine through.
- **NVIDIA driver 616.41** or newer.
- **50 GB of free disk space**, and the internet for the 45 GB model download.

## Streaming 4-bit weights at memory speed

Writing text one token at a time is not limited by arithmetic on this GPU. It is limited by **reading the weights**.
To produce a token, the model has to read every weight it uses once: the attention and dense layers, the output
head, and the 8 of 256 experts the router picks in each of the 40 layers. As shipped, that is 4.84 GiB per token. The
GPU can read its memory at about 280 GB/s, so a pass over the weights takes about 18 ms, and the tensor cores sit
mostly idle while the bytes arrive.

```
  GPU memory (256 bits wide)                               the GPU (48 SMs)
  ┌───────────────────────────────┐                      ┌───────────────────────────┐
  │ 1011 0110 1101 0011 1110 1001 │    about 280 GB/s    │ FP4 ─▶ f16 in registers   │
  │ 0101 1100 0111 1010 0001 1101 │ ═══════════════════▶ │ tensor cores multiply     │──▶ 1 to 32 tokens
  │ 1110 0011 1001 0110 1011 0100 │   every byte read    │ the last token + drafts   │    per pass
  └───────────────────────────────┘   once per pass      └───────────────────────────┘
   a few GB of active weights
```

So the speed comes down to three things:

- **Stream without pauses.** Nibbler's kernels start streaming their weights while the kernel before them is still
  finishing, and decode the 4-bit values in registers on the way to the tensor cores. A decode round has no idle
  gaps between its kernels.
- **Read fewer bytes.** The experts ship in 4 bits (a *nibble* per weight) and stay that way. The other layers ship
  in 16 bits (a whole family of four nibbles per weight); Nibbler puts them on a diet of 4 or 8 bits wherever the
  quality gate allows it.
- **Get more tokens out of each pass.** One read of the weights serves every row of a pass (more rows only touch more
  experts), so every pass checks the last token together with up to 31 drafted guesses, and keeps all the guesses
  that were right.
  On new code a pass of about 18 ms keeps about 4 tokens: some 230-260 tok/s. When the answer copies the prompt
  (rewrites, edits), it keeps many more: 520-830 tok/s.

## Speed

Nibbler measured on 2026-12-10, the other two earlier with the same coding speed test; all on this machine, with
nothing else running. All numbers are tokens per second, as reported by each server's own timings.

```
Writing new code, one request             (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp  Q6   ████████ 78-82
  Basalt     FP4  ███████████████▒ 145-159
  Nibbler    FP4  ███████████████████████▒▒▒ 232-257

Rewriting a whole file                    (█ = 20 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp  Q6   █████ 92-100
  Basalt     FP4  ████████████▒▒ 246-271
  Nibbler    FP4  ██████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 520-832

4 requests at once, all together          (█ = 10 tok/s)
  llama.cpp  Q6   ████████████████ 157
  Basalt     FP4  ██████████████████████████████ 303
  Nibbler    FP4  █████████████████████████████████████████████ 451

Reading a 32K-token prompt                (█ = 200 tok/s)
  llama.cpp  Q6   ██████████ about 2,000
  Basalt     FP4  ████████████████████████████████ 6,421
  Nibbler    FP4  ███████████████████████████████ 6,232
```

The full run:

| Test (C++ / C# / JS) | Nibbler | Basalt 0.7.1 | llama.cpp |
| --- | ---: | ---: | ---: |
| Write new code | 232 / 257 / 254 | 145-159 | 78-82 |
| Rewrite a whole file | 832 / 520 / 559 | 246-271 | 92-100 |
| Edit a file as an agent does | 544 / 520 / 530 | - | - |
| Write tests | 236 / 299 / 311 | 157-201 | - |
| Think, then code | 185 / 184 / 191 | 93-117 | - |
| **Writing, average of the 15 tests** | **272** | 138 (12 tests) | 81 (12 tests) |
| Read a 4K / 32K / 128K-token prompt | 6,070 / 6,232 / 5,826 | 5,845 / 6,421 / 6,243 | about 2,000 |
| 1 / 2 / 4 / 8 requests at once, all together | 256 / 344 / 451 / 589 | 150 / 231 / 303 / 432 | - / - / 157 / - |

- **Nibbler:** master 114d7d9, server defaults, 192K context, 8 slots.
- **Basalt 0.7.1:** the fastest engine for this model on this machine before Nibbler. Same FP4 checkpoint, measured
  on 2026-12-08. The code-edit tests did not exist yet.
- **llama.cpp:** the Q6 GGUF with DFlash 2 (CUDA build), from the earlier LlamaServer runs.

The rewrite and edit tests are fast because the answer mostly copies the prompt. For those, Nibbler drafts with
prompt lookup, up to 31 tokens per round, instead of the 7 of the DFlash drafter.

## How it is measured

**The speed test.** It sends real coding-agent requests, the way an editor agent sends them:
- writing new code, rewriting a whole file, editing a file in a few places and sending it back whole, writing tests,
  and thinking before coding, each in C++, C# and JavaScript;
- reading prompts of 4K, 32K and 128K tokens;
- 1 to 64 requests at once.

Every request uses seed 42 with the prompt cache off, and every reading prompt starts with a fresh mark, so no
engine answers from a cache. The numbers are the server's own `timings`. "Peak" is the fastest second of writing.

**Noise is real, and treated as such:**
- the GPU's speed drifts by about 10 % between sessions;
- the same text runs about ±5 % from one run to the next, because draft choices depend on timing;
- one prompt can be 15 % faster than another.

So a change is judged only by A/B runs that alternate within one session (A B B A), never against yesterday's
number.

**The byte model.** Decoding on this GPU is a memory-read problem. As shipped, one decoded token reads 4.84 GiB of
weights, and the GPU reads its own memory at 272-297 GB/s. The engine is designed by this budget: every decision
either removes bytes or hides the time that is not spent reading them.
`docs/design/00-architecture.md` holds the model and every decision with its measurement.

**Correct before fast.** Many tests check that results are *bit-identical*, so every optimization must keep the
exact same bits unless it is a declared precision change:
- a decode window against token by token;
- chunked prompt reading against reading the prompt in decode windows;
- a resumed conversation against a fresh one;
- 8 slots against 1.

The full suite has 48 test runs of about a minute each, and it runs before every merge.

**The quality gate.** Every lossy change (8-bit or 4-bit weights, 8-bit activations, approximate head) must pass
the gate in `tests/gate`. The gate replays 35 documents, 34,860 positions of chat, code, copy and agent traffic,
and compares each candidate against the full-precision reference:
- KL divergence;
- top-1 agreement;
- the change in log-likelihood of the true next token, with bootstrap 95 % bounds and a budget per change and for
  all changes together.

The gate rejected many ideas, among them 4-bit hyper-connection weights, 4-bit expert activations, dynamic expert
skipping, and 8-bit attention values and outputs in the middle layers.

## How it gets its speed

```
                 ┌──────────── one decode round = one CUDA graph ─────────────┐
 last token ───▶ │ 40 layers ──▶ output head ──▶ accept ──▶ commit            │──▶ 1 to 32 tokens
 + drafts        │     │                           │                          │
                 │     └──▶ taps ──▶ DFlash 2 ◀────┘ ──▶ next 7 drafts        │
                 └──────────── or: prompt lookup, up to 31 drafts ────────────┘
```

- **One CUDA graph per round.** Every kernel uses programmatic dependent launch: it streams its weights while the
  kernel before it finishes. The host spins on a mapped done word. Launch cost is close to zero: a graph node
  costs 0.44-0.75 µs, a plain launch 18 µs.
- **4-bit matrix products at the read ceiling.** The weights are stored in fragment order and decoded from FP4 to
  f16 in registers (`cvt.rn.f16x2.e2m1x2`), then fed to `mma.m16n8k16`. This runs at 102-104 % of the measured
  streaming rate.
- **Speculative decoding, chosen every round.** DFlash 2 drafts 7 tokens; prompt lookup drafts up to 31 tokens
  when the answer copies the prompt. A cost model learnt online picks the draft source and length that give the
  most tokens per millisecond. Sampled requests use speculative sampling.
- **Fewer bytes where the gate allows:**
  - dense layers in 4-bit with our own GPTQ-style calibration (a few sensitive matrices stay NVFP4);
  - 8-bit activations;
  - hyper-connections in E4M3;
  - an output head that screens all 248K tokens in NVFP4 and computes the top 128 exactly.
- **Prompt reading** in chunks of up to 8,192 rows on 8-bit weights, at about 6,000-6,400 tok/s. Reads shorter
  than 4,096 tokens use the 4-bit path, so the drafter sees the same states as in decoding.
- **Several requests at once:**
  - up to 32 slots in one round (the server's default is 8);
  - prompt reading interleaved with other slots' decode rounds;
  - a conversation cache with snapshots and reference-counted KV pages, so a follow-up request reads only its new
    tokens.

## Install

**What it needs:** see [Requirements](#requirements).

**The easy way: the [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App).** A small Windows app that lives
in the tray. Its setup checks the laptop, installs the latest server release and downloads the model; then it loads
and unloads the model with one click, shows the live speed and the experts each token goes through, puts every
server setting in a form and has a built-in benchmark. It installs into the same folder and layout as the zip below,
so either can update or repair what the other installed.

**The zip:** download `Nibbler-<version>-win-arm64.zip` from the [releases](https://github.com/HelgeMagnusKeck/Nibbler/releases), unpack it and
double-click **`Install Nibbler.cmd`**.
- It checks the laptop first and says how to fix anything that is missing.
- It copies Nibbler to `%LOCALAPPDATA%\Nibbler` (no admin rights needed).
- It downloads the model files from Hugging Face, at the exact versions Nibbler was tested with, and checks every
  file by its SHA-256. The checkpoint and the drafter come from their original repositories, Nibbler's 4-bit dense
  layers from [their own](https://huggingface.co/HelgeKeck/Qwen4-35B-A3B-NVFP4-Nibbler).
- Downloads run through Windows BITS: a download that stops resumes when you run the installer again.
- Running it again repairs or updates an installation and keeps model files that are already right.

**Use:** Start Menu → Nibbler → **Start Nibbler**. The server listens on `http://127.0.0.1:8085`. Settings (port,
context, slots, LAN access, API key, cache size, images and the server's other options) are in `settings.json` in the
install folder; the comment at the top of `start-nibbler.ps1` lists every key.

**Start with Windows:** the installer asks whether Nibbler should start when you sign in (no by default;
`-Autostart` says yes without asking). Its window then opens minimized, and it holds about 29 GB of GPU memory until
you stop it. Run the installer again to change the answer.

**Offline:** `Install Nibbler.cmd -Source E:\models -Link` takes the model files from a folder or drive instead of
downloading them (`-Link` makes hard links on the same drive).

**Uninstall:** Start Menu → Nibbler → Uninstall Nibbler. It asks whether to keep the model files.

To make the zip: `tools\release\build-release.ps1`, then `tools\release\package.ps1`.

## Running it (from the repository)

```powershell
.\build.cmd main all                         # MSVC Arm64 + CUDA 13.5 + CMake/Ninja; binaries in build\main\bin
pwsh -File tools\start-nibbler.ps1           # newest build, port 8085, 192K context, 8 slots
pwsh -File tools\stop-nibbler.ps1
```

`start-nibbler.ps1` takes these options: `-Build <name>`, `-Port`, `-Ctx`, `-Slots`, `-Listen 0.0.0.0` (for the
LAN, together with `-ApiKey`), `-PromptK8 on|off` and `-KvGib <GiB>` (memory for the conversation cache; by default
4 to 16 GiB, whatever the GPU share has free, and less than 4 when even that does not fit), `-Models <folder>` (a
models folder such as an installation's `%LOCALAPPDATA%\Nibbler\models`) and `-W4File <file>` (another dense W4 side
file; an installation reads `w4File` from its settings.json, as the Nibbler app does). The model loads in about
10-15 s. `nibbler.exe` itself also takes `--no-vision`, `--image-max-pixels` (default 4,194,304),
`--image-cache-mib` (default 512) and `--no-image-fetch` (no downloads: picture URLs are refused).

The API and the dashboard: see [API compatibility](#api-compatibility) and [Features](#features).

**Switches** (environment, read at start):

| Variable | Default | What it does |
| --- | --- | --- |
| `NIBBLER_PROMPT_K8` | `1` | Read prompt chunks with 8-bit weights. `0`: use the 4-bit weights, about 6 % slower reading. |
| `NIBBLER_PROMPT_K8_MIN` | `4096` | Reads shorter than this use the 4-bit path. `0`: 8-bit for every read. |
| `NIBBLER_HEAD_APPROX` | `128` | Top tokens the output head computes exactly after its NVFP4 screen. |
| `NIBBLER_SPEC` | sampled: `rs` | `match` gives seed-repeatable sampled text instead of speculative sampling. |
| `NIBBLER_STAGE2` | serving set | The precision groups in use. `nibbler-run` uses the serving set too; other test programs need it given explicitly. |

## Repository map

```
src/<part>/     the server, one folder per component: load, model, kern/{moe,gdn,qsa,hc,head,draft,ple,prod},
                engine (forward pass, decode round, batching, cache), chat, text, json, net, server,
                media (pictures and video in), vision (the vision tower)
tests/<part>/   test programs: each prints what it checked and exits 0 or 1, in about a minute
third_party/    the one library by others in the build: stb_image (picture decoding)
tests/gate/     the quality gate and its reference
docs/spec/      how the model works, one file per part, with formulas, tensor names and shapes
docs/design/    the architecture and the measurement behind every decision
docs/research/  decode and kernel techniques from other engines and papers
lab/            GPU micro-benchmarks: one question, one program, one number
probe/          the hardware probe
tools/          gpu.ps1 (one GPU program at a time), start/stop scripts, gate and calibration tools
```

`AGENTS.md` holds the house rules:
- this machine only;
- our own code, and code by others only under a license that keeps Nibbler MIT and where it pays (today stb_image
  and FFmpeg, both for the image support, see below);
- references are read, never copied;
- one copy of every weight;
- every test about a minute at most;
- every claim measured.

## License

Nibbler's code and documentation are under the [MIT License](LICENSE). The model is not part of this repository:
the Qwen4-35B-A3B checkpoint and the DFlash 2 drafter are downloaded separately and keep their own licenses. The
test data in `tests/` holds text and numbers that the model produced (some of it through Basalt), not code.

The image support uses code by others, under licenses that let Nibbler stay MIT ([third_party](third_party/README.md)):
stb_image (MIT or public domain) is built in ([notices](installer/THIRD-PARTY-NOTICES.md)); FFmpeg, for video, is an
external program that Nibbler runs when it is on the PATH, never linked or shipped.

---

<sub>The pictures are made by code: `docs/brand/mark.py` holds the mark (a brain with a Pac-Man mouth) and writes
its SVGs, `docs/readme/banner.py` writes `banner.svg`, and `stats.py` writes the scoreboard `stats.svg`.</sub>
