# Nibbler

**Streams 4-bit weights at memory speed.**

Nibbler is a high-performance, lightweight inference server for **Qwen4-35B-A3B**, a coding model, in NVIDIA's 4-bit
NVFP4 format. It is written from scratch in C++ and CUDA for the **NVIDIA RTX Spark** platform, and it does one
thing: run this one model on this one chip as fast as the memory can deliver its weights.

<p align="center">
  <img src="docs/readme/stats.svg" alt="1,249 tok/s rewriting a C++ file, 575 tok/s editing a file, 264 tok/s writing new code, 572 tok/s with 8 requests at once, 8,047 tok/s prefill at its fastest, 411 tok/s mean speed of 15 writing tests" width="100%">
</p>

- **Fast.** 220-260 tokens a second on new code and up to 1,250 rewriting a file. It writes code faster than every
  other engine we have measured for this model on this machine ([Speed](#speed)).
- **Lightweight.** The whole server is an 8 MB download: one program, with no Python, no runtime and no CUDA
  libraries to install. It loads the model in 10 to 15 seconds. (The model itself is a separate 45 GB download.)
- **No shortcuts on quality.** The model is not shrunk to get these numbers: its experts are read exactly as NVIDIA
  shipped them, and every other saving has to pass a quality gate against the full-precision model
  ([Fast without shrinking the model](#fast-without-shrinking-the-model)).
- **Made for coding agents.** It speaks the OpenAI and Anthropic APIs, with tool calls, thinking, pictures, videos
  (with FFmpeg installed), a context of up to 1M tokens, several requests at once and a cache for long conversations ([Features](#features)).
- **Yours alone.** It runs entirely on the laptop, with no cloud and no account, and it answers only this computer
  unless you open it to your network.

<p align="center">
  <a href="https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4"><img src="docs/readme/nvidia.svg" alt="nvidia/Qwen4-35B-A3B-NVFP4: NVIDIA's NVFP4 checkpoint, now Nibbler's default; GPQA Diamond 86.7 (BF16 86.5), mean NLL 3.7262 (RadixArk 3.7257)" width="100%"></a>
</p>

> **New: NVIDIA's own checkpoint.** Nibbler now runs
> **[nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4)**, which NVIDIA quantized from
> Qwen's official Qwen4-35B-A3B. It is the default for new installations, and on Nibbler's quality set it scores the
> same as the RadixArk checkpoint Nibbler was built on ([The model files](#the-model-files)).

Nibbler serves **Qwen4-35B-A3B** (the 4-bit NVFP4 checkpoint) with the **DFlash 2** drafter, and nothing else. It
is built for **one machine**: the Surface Laptop Ultra with the NVIDIA N1X (Blackwell GPU, sm_121a, 48 SMs,
128 GB LPDDR5X that the GPU and Windows share). It has no portability layer, no fallbacks and no "if the GPU
supports" branches. Every kernel is written for this chip, and every trick is kept only if a measurement on this
machine says it pays.

The server is **our own code** where the speed is: about 47,000 lines of C++23 and CUDA, built on the C++ standard
library, the Win32 API and the CUDA runtime, with no Python. Every GPU kernel is our own, the vision tower's
included. The one library by others in the server is stb_image, which decodes pictures (see [License](#license)).
Other engines (Basalt, Strata, llama.cpp) and the reference PyTorch model were read to understand the model, never
copied.

A [*nibble*](https://en.wikipedia.org/wiki/Nibble) is 4 bits, half a byte. Nibbler eats them at memory speed.

**Want to run it?** You need the laptop above ([Requirements](#requirements)). Then there are two ways
([Install](#install)):

- **The server on its own:** unpack the release zip and double-click its installer. It needs nothing else.
- **With the [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App):** an optional Windows app that sets up
  the server and the model for you and starts and stops it with one click.

## Contents

- **What it is:** [Features](#features)
- **Why it is fast:** [Speed](#speed) · [Benchmarks](BENCHMARKS.md) · [Fast without shrinking the model](#fast-without-shrinking-the-model) ·
  [How it gets its speed](#how-it-gets-its-speed) · [How it is measured](#how-it-is-measured)
- **Run it:** [Requirements](#requirements) · [Install](#install) · [API compatibility](#api-compatibility) ·
  [Pictures and video](#pictures-and-video)
- **Work on it:** [Running it from the repository](#running-it-from-the-repository) ·
  [Repository map](#repository-map) · [License](#license)

## Features

**Speed and quality**

- **Fast on a laptop:** 220-260 tok/s writing new code, 540-1,250 tok/s rewriting or editing a file with wide copy
  rounds on (520-830 without), 130-160 tok/s writing prose, 7,200-8,000 tok/s prefill (reading the prompt) up to 128K tokens and 5,093 at 1M ([Speed](#speed)).
- **Speculative decoding, chosen every round:** the DFlash 2 drafter guesses 7 tokens, or prompt lookup up to 31 when
  the answer copies the prompt (up to 127 once a copy is confirmed, with wide copy rounds on). Sampled requests use
  speculative sampling.
- **Several requests at once:** 8 slots by default (up to 32), 572 tok/s in total with 8.
- **Conversation cache:** an agent sends its whole conversation with every request; Nibbler reads only the new
  tokens, for several conversations at once.
- **Quality checked:** every 4-bit or 8-bit shortcut passes a gate against the full-precision model
  ([Fast without shrinking the model](#fast-without-shrinking-the-model)).

**For coding agents**

- **The APIs agents use:** OpenAI Chat Completions, Completions and Responses, Anthropic Messages, and the llama.cpp
  server's helper routes ([API compatibility](#api-compatibility)).
- **Up to 1M tokens of context,** the model's longest; 192K by default (`ctx` in `settings.json`, or the app's
  settings).
- **Thinking under control:** reasoning effort `off`, `low`, `high` or `xhigh`, thinking budgets, and a thinking that
  runs too long or in a loop is wrapped up so the model still answers.
- **Tool calls,** forced ones too. A client that shuffles its tools between requests keeps its cached prompt.
- **Images and video:** pictures (JPEG, PNG, BMP, GIF and more) in all three chat APIs, video when FFmpeg is on the
  PATH. The model's vision tower reads a 1024 x 1024 picture in about 0.1 s; a picture sent again comes from a
  cache. Text is read and written as fast as without image support
  ([Pictures and video](#pictures-and-video)).

**Seeing what it does**

- **A dashboard** at `http://127.0.0.1:8085/`: the slots, and what each agent is doing, thinking and calling as it
  streams.
- **A view into the model:** `/api/routes` gives every token's routed experts, 8 of 256 in each of the 40 layers,
  which the Nibbler App shows as they happen.

**Setting it up**

- **One-click install** on Windows: checks the machine, downloads and verifies the model, resumes broken downloads,
  can start with Windows, and has an uninstaller ([Install](#install)).
- **LAN access** with an API key, if you want it.

## Speed

All numbers are tokens per second, as each server's own timings report them, on this machine with nothing else
running, all three with the same coding speed test ([How it is measured](#how-it-is-measured)) and the same 4-bit
model. Nibbler was measured on 2026-12-10 with the server defaults and on 2026-12-17 as server 0.4.2 with its speed
options; Basalt 0.8.0 and llama.cpp b13358 on 2026-12-17. Every number, with charts for every test:
**[Benchmarks](BENCHMARKS.md)**.

```
Writing new code, one request             (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp  FP4  ██████ 57-58
  Basalt     FP4  ███████████████▒▒ 149-166
  Nibbler    FP4  ██████████████████████▒▒▒▒ 224-257

Rewriting a whole file                    (█ = 20 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp  FP4  ████ 74-81
  Basalt     FP4  ███████████████▒▒▒ 291-358
  Nibbler    FP4  ████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 563-1,249 (wide copy rounds on)

Writing prose: story, essay, letter, translation  (█ = 5 tok/s, mean of 6 tests)
  llama.cpp  FP4  ██████████ 48
  Basalt     FP4  █████████████████████ 103
  Nibbler    FP4  ███████████████████████████████████ 174

8 requests at once, all together          (█ = 20 tok/s)
  llama.cpp  FP4  ███████ 134                          ~35 tok/s each (4 slots: the other 4 wait)
  Basalt     FP4  ████████████████████████ 481         ~61 tok/s each
  Nibbler    FP4  █████████████████████████████ 572    ~76 tok/s each

Prefill: reading a 32K-token prompt       (█ = 200 tok/s)
  llama.cpp  FP4  █████████████ 2,547
  Basalt     FP4  ████████████████████████████████████ 7,198
  Nibbler    FP4  ███████████████████████████████████████ 7,867

Prefill: reading a 256K-token prompt      (█ = 200 tok/s)
  llama.cpp  FP4  ██████████ 2,000
  Basalt     FP4  █████████████████████████████████ 6,665
  Nibbler    FP4  ███████████████████████████████ 6,242

Prefill: reading a 1M-token prompt        (█ = 200 tok/s)
  llama.cpp  FP4  out of GPU memory
  Basalt     FP4  ████████████████████ 4,051
  Nibbler    FP4  █████████████████████████ 5,093
```

The full run:

| Test (C++ / C# / JS) | Nibbler 0.4.2, speed options | Nibbler, defaults | Basalt 0.8.0 | llama.cpp b13358 |
| --- | ---: | ---: | ---: | ---: |
| Write new code | 224 / 257 / 254 | 232 / 257 / 254 | 149 / 151 / 166 | 57 / 58 / 58 |
| Rewrite a whole file | **1,249** / 563 / 603 | 832 / 520 / 559 | 358 / 291 / 304 | 81 / 74 / 77 |
| Edit a file as an agent does | 575 / 543 / 560 | 544 / 520 / 530 | 314 / 284 / 287 | 81 / 78 / 77 |
| Write tests | 235 / 287 / 289 | 236 / 299 / 311 | 161 / 206 / 204 | 51 / 66 / 61 |
| Think, then code | 176 / 174 / 182 | 185 / 184 / 191 | 119 / 99 / 110 | 51 / 50 / 46 |
| **Writing, mean of the 15 tests' speeds** | **411** | 377 | 214 | 64 |
| Writing, all tokens over their writing time | 255 | 272 | 152 | 57 |
| Prose, mean of the 6 tests' speeds (story, essay, explanation, letter, rewrite, translation) | 174 | not measured | 103 | 48 |
| Prefill, a 4K / 32K / 128K-token prompt | 7,688 / 7,867 / 7,247 | 6,070 / 6,232 / 5,826 | 7,571 / 7,198 / 7,301 | 2,444 / 2,547 / 2,279 |
| Prefill, a 256K / 512K / 1M-token prompt | 6,242 / 5,875 / 5,093 | not measured | 6,665 / 5,469 / 4,051 | 2,000 / 1,623 / out of memory |
| 1 / 2 / 4 / 8 requests at once, all together | 262 / 419 / 466 / 572 | 256 / 344 / 451 / 589 | 155 / 257 / 370 / 481 | 49 / 89 / 138 / 134 |

- **Nibbler 0.4.2, speed options:** 2026-12-17, server 0.4.2 (commit 37437a8), the app's benchmark with 128K
  context, 4 slots, wide copy rounds at 128, the 16-bit index copy (Key16) and the 8-bit prompt path with the chunked
  GDN scan and the two-term 4-bit experts. Prefill in a second run the same day with 1M context, the 8-bit
  conversation cache and every prompt on the 8-bit path with all its options ([Benchmarks](BENCHMARKS.md) has the
  reads at every length). Requests at once in a third run with 8 slots. Rewrites and edits gain from wide copy rounds; new code, tests and
  thinking never take a wide pass, and their differences from the defaults run are within the run-to-run noise below.
- **Nibbler, defaults:** 2026-12-10, master 114d7d9, server defaults, 192K context, 8 slots.
- **Basalt 0.8.0:** the fastest engine for this model on this machine before Nibbler. Its own pack of RadixArk's
  NVFP4 checkpoint with the DFlash 2 drafter, 1M context, 8 requests at once, 8-bit conversation cache. Its prefill is
  close to Nibbler's: Nibbler is faster at 4K, 16K to 64K and from 512K up (at 1M 5,093 against 4,051 tok/s), Basalt
  at 8K and 128K to 256K. Nibbler writes faster in every test, 1.4 to 3.5 times as fast.
- **llama.cpp b13358:** NVIDIA's NVFP4 checkpoint converted to GGUF (the experts in its NVFP4 type, the rest BF16), the
  DFlash 2 drafter with 4 tokens, 256K context, its default 4 slots. With the drafter it does not start at 512K or
  more in a 64 GiB GPU share; the 512K read ran without it, and the 1M read ran out of GPU memory.
- **How the other two were measured:** the Nibbler App's benchmark sent by a script (the app's prompts and request
  body, each server's own timings), one test after another.
- **Prose:** [`tools/prosebench.py`](tools/prosebench.py), the same request body, 2026-12-17, all three engines in one
  session, the mean of two runs each; Nibbler 0.4.2 with 8 slots. Nibbler is 1.6 to 1.8 times as fast as Basalt in
  each of the 6 tests ([Benchmarks](BENCHMARKS.md#prose) has every test).

The rewrite and edit tests are fast because the answer mostly copies the prompt. For those, Nibbler drafts with
prompt lookup, up to 31 tokens per round, instead of the 7 of the DFlash drafter; with wide copy rounds on, up to
127 once a copy is confirmed.

## Fast without shrinking the model

**How other engines often get their numbers.** Some other engines reach their speed records for this model by making
it smaller than its makers shipped it: experts re-quantized to about 3 bits, whole layers in FP8, attention that reads
fewer of the past tokens, one selection shared by many rows. Their speed claims seldom come with a measurement of what
that costs in answer quality.

**What Nibbler does instead.** None of that:

- **The experts stay as shipped.** The routed experts, the bulk of the model, are read in the checkpoint's own
  4-bit NVFP4, byte for byte. Nothing is re-quantized below what NVIDIA shipped.
- **Every lossy step must pass a quality gate** against the full-precision model, on 34,860 positions of chat, code,
  copy and agent traffic (95 % bounds): KL divergence at most 0.005 per change (0.02 for all together), the same top
  choice on at least 99.9 % of the positions where the full model is sure, and at most +0.003 nats of next-token loss
  per change. As shipped, all changes together measure a mean KL divergence of 0.017 and agree with the full model's
  top choice on 99.88 % of those positions. The gate turned down 4-bit hyper-connection weights, 4-bit expert
  activations, dynamic expert skipping and 8-bit attention value and output weights in the middle layers; a
  selection shared by many rows was not built either, because it misses 6-32 % of the attention weight.
- **Drafting does not change the answer.** The full model checks every drafted token: greedy answers are the same
  tokens as without drafts, sampled answers follow the same distribution (speculative sampling).
- **Speed-ups that should change nothing are tested to change nothing.** Kernel rewrites, wide copy rounds, the
  16-bit index copy and the conversation cache are checked bit for bit against the plain path.
- **What does cost precision is opt-in and documented.** A few options for faster prompt reading trade a little
  precision; they are off by default, and their measured cost is written next to them. One is on by default because
  it moves long prompts *closer* to the full-precision model: the two-term 4-bit expert inputs for prompts of 4,096
  tokens and more (KL divergence 0.0115 against 0.0185 without it, and reading about 4-5 % faster).

The speed comes from engineering for one chip instead: kernels that stream the 4-bit weights at the GPU's read
ceiling, one CUDA graph per round with no idle gaps, the 16-bit layers trimmed to 4 or 8 bits only where the gate
allows it, and more accepted tokens per pass from drafting ([How it gets its speed](#how-it-gets-its-speed)).

## How it gets its speed

### Bytes decide the speed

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
  (rewrites, edits), it keeps many more: 520-830 tok/s, and up to 1,250 with wide copy rounds (an option: once a
  copy is confirmed, a pass checks up to 128 drafted tokens instead of 32).

The engine is designed by this byte budget (4.84 GiB per token, read at a measured 272-297 GB/s): every decision
either removes bytes or hides the time that is not spent reading them. `docs/design/00-architecture.md` holds the
model and every decision with its measurement.

### The techniques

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
- **Prompt reading** (prefill) in chunks of up to 8,192 rows on 8-bit weights, at about 7,200-8,000 tok/s up to
  128K tokens and 5,100 at 1M. Reads shorter
  than 4,096 tokens use the 4-bit path, so the drafter sees the same states as in decoding.
- **Several requests at once:**
  - up to 32 slots in one round (the server's default is 8);
  - prompt reading interleaved with other slots' decode rounds;
  - a conversation cache with snapshots and reference-counted KV pages, so a follow-up request reads only its new
    tokens.

## How it is measured

**The speed test.** It sends real coding-agent requests, the way an editor agent sends them:
- writing new code, rewriting a whole file, editing a file in a few places and sending it back whole, writing tests,
  and thinking before coding, each in C++, C# and JavaScript;
- reading prompts at every context length the Nibbler App offers, from 4K to 1M tokens;
- 1 to 64 requests at once.

Every request uses seed 42 with the prompt cache off, and every reading prompt starts with a fresh mark, so no
engine answers from a cache. The numbers are the server's own `timings`. "Peak" is the fastest second of writing.

**Noise is real, and treated as such:**
- the GPU's speed drifts by about 10 % between sessions;
- the same text runs about ±5 % from one run to the next, because draft choices depend on timing;
- one prompt can be 15 % faster than another.

So a change is judged only by A/B runs that alternate within one session (A B B A), never against yesterday's
number.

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

The bounds, what the shipped set measures against them and the ideas the gate turned down:
[Fast without shrinking the model](#fast-without-shrinking-the-model).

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

## Install

### The easy way: the Nibbler App (optional)

The [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App) is a small Windows app that lives in the tray.
Its setup checks the laptop, installs the latest server release and downloads the model. Then it loads and unloads
the model with one click, shows the live speed and the experts each token goes through, puts every server setting in
a form and has a built-in benchmark. It installs into the same folder and layout as the zip below, so either can
update or repair what the other installed.

### The server on its own: the zip

The server runs without the app. Download `Nibbler-<version>-win-arm64.zip` from the
[releases](https://github.com/HelgeMagnusKeck/Nibbler/releases), unpack it and double-click
**`Install Nibbler.cmd`**.
- It checks the laptop first and says how to fix anything that is missing.
- It copies Nibbler to `%LOCALAPPDATA%\Nibbler` (no admin rights needed).
- It downloads the model files from Hugging Face, at the exact versions Nibbler was tested with, and checks every
  file by its SHA-256. The checkpoint and the drafter come from their original repositories, Nibbler's 4-bit dense
  layers from [their own](https://huggingface.co/HelgeKeck/Qwen4-35B-A3B-NVFP4-Nibbler).
- It offers two checkpoints, NVIDIA's by default ([The model files](#the-model-files)).
- Downloads run through Windows BITS: a download that stops resumes when you run the installer again.
- Running it again repairs or updates an installation and keeps model files that are already right.

### After the install

**Use:** Start Menu → Nibbler → **Start Nibbler**. The server listens on `http://127.0.0.1:8085`. Settings (port,
context, slots, LAN access, API key, cache size, images and the server's other options) are in `settings.json` in the
install folder; the comment at the top of `start-nibbler.ps1` lists every key.

**Start with Windows:** the installer asks whether Nibbler should start when you sign in (no by default;
`-Autostart` says yes without asking). Its window then opens minimized, and it holds about 29 GB of GPU memory until
you stop it. Run the installer again to change the answer.

**Offline:** `Install Nibbler.cmd -Source E:\models -Link` takes the model files from a folder or drive instead of
downloading them (`-Link` makes hard links on the same drive).

**Uninstall:** Start Menu → Nibbler → Uninstall Nibbler. It asks whether to keep the model files.

### The model files

The installer and the app download the model from Hugging Face. Two checkpoints are offered, with the same 124,267
tensors:

- **NVIDIA's** ([nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4), the default), which
  NVIDIA quantized from Qwen's official Qwen4-35B-A3B with its Model Optimizer (Apache 2.0);
- **RadixArk's** ([RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)), the
  checkpoint Nibbler was built on, used until 0.3.0.

Everything outside the routed experts is the same bytes in both; they differ only in how the experts' 4-bit weights
were rounded. So the same kernels read the same bytes per token for both, and on Nibbler's quality set they score the
same within the noise (mean NLL 3.7262 vs 3.7257 nats on the prompts, 0.8689 vs 0.8691 on the answers). NVIDIA's own
evaluation puts its NVFP4 level with the BF16 model (GPQA Diamond 86.7 vs 86.5).

An installation keeps the checkpoint it has; `install.ps1 -Checkpoint nvidia|radixark` (or the app's setup) switches.

## API compatibility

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

**Not supported:** JSON mode and structured output (`response_format`), `logit_bias`, embeddings, audio and image
generation. Requests for them get a clear error, not a wrong answer.

How pictures and videos are sent: [Pictures and video](#pictures-and-video).

## Pictures and video

Pictures (JPEG, PNG, BMP, GIF and more) work in all three chat APIs; video works when FFmpeg is on the PATH. The
model's vision tower reads a 1024 x 1024 picture in about 0.1 s and a 2048 x 2048 one in 0.75 s, and a picture sent
again comes from a cache.

Pictures and videos come inside the request, as `data:` URLs or base64, or by `http://` or `https://` URL. Nibbler
fetches a URL itself: at most 20 MB, about 10 s per wait and 20 s in all, redirects followed, through the system's
proxy settings. It keeps 64 MB of fetched pictures by URL, so an agent that sends its whole conversation every round
does not make it download a picture again, and a link that failed gives the same error for a minute without a new
try.

A tool result that holds a picture read as text (an agent's fetch tool that decodes every download as text, such as
Cline's `fetch_web_content`) gets the picture itself after it, and a note in place of the unreadable bytes.

`--no-image-fetch` (settings.json `"imageFetch": false`) turns fetching off: then URLs are refused and tool results
stay as sent. A picture larger than 4.2 megapixels is scaled down (`--image-max-pixels`), never refused.

### What image support costs

In short: text is read and written as fast as with a text-only server, and pictures take about 1.6 GB of GPU memory,
which comes out of the conversation cache when the GPU share is small.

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

## Running it from the repository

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

**Switches** (environment, read at start):

| Variable | Default | What it does |
| --- | --- | --- |
| `NIBBLER_PROMPT_K8` | `1` | Read prompt chunks with 8-bit weights. `0`: use the 4-bit weights, about 6 % slower reading. |
| `NIBBLER_PROMPT_K8_MIN` | `4096` | Reads shorter than this use the 4-bit path. `0`: 8-bit for every read. |
| `NIBBLER_HEAD_APPROX` | `128` | Top tokens the output head computes exactly after its NVFP4 screen. |
| `NIBBLER_SPEC` | sampled: `rs` | `match` gives seed-repeatable sampled text instead of speculative sampling. |
| `NIBBLER_STAGE2` | serving set | The precision groups in use. `nibbler-run` uses the serving set too; other test programs need it given explicitly. |

**Making the release zip:** `tools\release\build-release.ps1`, then `tools\release\package.ps1`.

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

<sub>The pictures are made by code: `docs/readme/stats.py` writes the scoreboard `stats.svg`, and
`tools/release/make_icon.py` writes the shortcuts' icon `installer/nibbler.ico`.</sub>
