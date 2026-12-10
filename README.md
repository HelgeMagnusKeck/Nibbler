<p align="center">
  <img src="docs/readme/banner.svg" alt="Nibbler: a small critter eating 4-bit nibbles next to the word NIBBLER" width="100%">
</p>

<p align="center"><b>A from-scratch C++/CUDA inference server for one model on one machine, built for speed.</b></p>

<p align="center">
  <img src="docs/readme/stats.svg" alt="832 tok/s rewriting a file, 544 tok/s editing a file, 257 tok/s writing new code, 589 tok/s with 8 requests at once, 6,232 tok/s reading a 32K prompt, 272 tok/s average of 15 writing tests" width="100%">
</p>

<p align="center"><b>832 tok/s</b> rewriting a file · <b>257 tok/s</b> writing new code · <b>589 tok/s</b> with 8 requests at
once · <b>6,232 tok/s</b> reading a 32K prompt. A 35-billion-parameter model on a <i>laptop</i>, about 3x as fast as
llama.cpp on the same machine.<br><a href="#how-it-is-measured">How it is measured ↓</a></p>

---

Nibbler serves **Qwen4-35B-A3B** (the 4-bit NVFP4 checkpoint) with the **DFlash 2** drafter, and nothing else. It
runs on **one machine only**: the Surface Laptop Ultra with the NVIDIA N1X (Blackwell GPU, sm_121a, 48 SMs,
128 GB LPDDR5X that the GPU and Windows share). It has no portability layer, no fallbacks and no "if the GPU
supports" branches. Every kernel is written for this chip, and every trick is kept only if a measurement on this
machine says it pays.

The server is **100 % our own code**: about 39,000 lines of C++23 and CUDA, built on the C++ standard library, the
Win32 API and the CUDA runtime. It uses no cuBLAS, no cuDNN, no third-party libraries and no Python. Other engines
(Basalt, Strata, llama.cpp) and the reference PyTorch model were read to understand the model, never copied.

A [*nibble*](https://en.wikipedia.org/wiki/Nibble) is 4 bits, half a byte. Nibbler eats them at memory speed.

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

**What it needs:**
- a Windows 11 on Arm laptop with the NVIDIA N1X GPU and 128 GB of memory;
- at least 32 GB of that memory given to the GPU (*NVIDIA app → System → Advanced → GPU memory*, then restart);
- NVIDIA driver 616.41 or newer;
- 50 GB of free disk space, and the internet for the 45 GB model download.

**How:** download `Nibbler-<version>-win-arm64.zip` from the [releases](https://github.com/HelgeMagnusKeck/Nibbler/releases), unpack it and
double-click **`Install Nibbler.cmd`**.
- It checks the laptop first and says how to fix anything that is missing.
- It copies Nibbler to `%LOCALAPPDATA%\Nibbler` (no admin rights needed).
- It downloads the model files from Hugging Face, at the exact versions Nibbler was tested with, and checks every
  file by its SHA-256. The checkpoint and the drafter come from their original repositories, Nibbler's 4-bit dense
  layers from [their own](https://huggingface.co/HelgeKeck/Qwen4-35B-A3B-NVFP4-Nibbler).
- Downloads run through Windows BITS: a download that stops resumes when you run the installer again.
- Running it again repairs or updates an installation and keeps model files that are already right.

**Use:** Start Menu → Nibbler → **Start Nibbler**. The server listens on `http://127.0.0.1:8085`. Settings (port,
context, slots, LAN access, API key) are in `settings.json` in the install folder.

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
LAN, together with `-ApiKey`) and `-PromptK8 on|off`. The model loads in about 10-15 s.

**API.** The server speaks the APIs that coding agents use:
- `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (Anthropic style) and `/v1/responses`, streaming or
  not, with tools and `reasoning_effort` (`off`, `low`, `high`, `xhigh`);
- `/tokenize`, `/detokenize`, `/apply-template`, `/health`;
- llama-server's `/slots` and a JSON `/metrics`.

A dashboard at `/` shows the slots and what each agent is doing. The model id is `qwen4-35b-a3b-nibbler`.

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
                engine (forward pass, decode round, batching, cache), chat, text, json, net, server
tests/<part>/   test programs: each prints what it checked and exits 0 or 1, in about a minute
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
- only our own code;
- references are read, never copied;
- one copy of every weight;
- every test about a minute at most;
- every claim measured.

## License

Nibbler's code and documentation are under the [MIT License](LICENSE). The model is not part of this repository:
the Qwen4-35B-A3B checkpoint and the DFlash 2 drafter are downloaded separately and keep their own licenses. The
test data in `tests/` holds text and numbers that the model produced (some of it through Basalt), not code.

---

<sub>The banner is made from text: `docs/readme/banner.py` writes `banner.svg`, and `stats.py` writes the scoreboard `stats.svg`.</sub>
