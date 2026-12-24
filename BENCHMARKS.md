# Benchmarks

The full numbers behind the [README's Speed section](README.md#speed), measured on one machine: the Surface Laptop
Ultra with the NVIDIA RTX Spark N1X (128 GB, 64 GB of it given to the GPU), Windows 11 on Arm, with nothing else
running. Every engine runs the same model, Qwen4-35B-A3B with its experts in NVIDIA's 4-bit NVFP4, and the same tests.
All speeds are tokens per second. How close each engine's output is to Qwen's original BF16 model (KL divergence,
same top token, perplexity): [Accuracy against the original BF16 model](README.md#accuracy-against-the-original-bf16-model).

## The tests

The page follows the seven sections of the Nibbler App's benchmark (its *Benchmark* page).
[`tools/appbench.py`](tools/appbench.py) sends the same tests by script: the same prompts, request bodies and figures.

- **Writing code:** new code, rewriting a whole file, an agent's edit (a few changes, then the whole file back),
  writing tests for code it was given, and thinking before coding, each in C++, C# and JavaScript (15 tests).
- **Writing prose:** a short story, an essay, an explanation for a 14-year-old and a letter (about 400-800 words
  each), a passage rewritten in the present tense and the same passage translated into German (6 tests).
- **Files with line numbers:** a whole file rewritten and an agent's edit, with the file shown the way coding agents'
  read tools show it: `cat -n` numbers, arrows, colons, bars, and without numbers (10 tests).
- **Prefill:** a prompt of source code at every context length the App offers (97 % of 4K, 8K, 16K, 32K, 64K, 128K,
  192K, 256K, 512K and 1M tokens), then a one-word answer.
- **Time to first token:** a short prompt, the next turn of a conversation already in the cache, a 31K-token prompt,
  and four prompts of 1K to 15K tokens sent at once.
- **Agent turns:** a coding agent's session with tools, five requests in a row in one conversation: the task (with
  an 11.5K-token system prompt and tool list), a file read, the edit made, a build error, the tests pass.
- **Several requests at once:** the C# new-code request sent 1, 2, 4 and 8 times at the same moment (16 and 32 times
  too on a server with 32 slots); in the App 0.3.12 and `tools/appbench.py` also as many different
  coding requests at once (Go, Rust, TypeScript, ...).

Every request is sampled at the server's default temperature (1.0), with seed 42; requests sent at the same moment
have seeds of their own (42, 43, 44, ...), so they write different replies, as an agent's helpers do. The prompt cache
is off, except for the cached next turn and the agent's session, and every reading prompt starts with a fresh mark, so
no test is answered from a cache. The speeds are each server's own timings where it reports them; the time to first
token runs from the request sent to its first text. How the numbers are judged (noise, A B B A runs):
[How it is measured](README.md#how-it-is-measured).

## Nibbler 0.4.12: the defaults and Ultra mode

Server 0.4.12, installed from its release package, 1M context, 8 slots, in one session:

- **Default:** the server's defaults (the 8-bit conversation cache, the 8-bit prompt path with the options that
  passed the quality gate, wide copy rounds, Key16, snapshots every 8,192 tokens). Every speed option of the default
  set gives the same text as the model's own exact decoding.
- **Ultra:** `--ultra --block-verify`, everything on. Ultra mode keeps a drafted token the exact test refused when it
  is among the model's 3 most likely with at least a tenth of the best one's probability, for greedy and sampled
  requests, and keeps the linear attention state in 16 bits; the text changes a little. Block verification (exact)
  checks a sampled draft as a block instead of token by token; since 2026-12-22 it is always on and the option is
  gone, so `--ultra` alone runs what was measured here.
- **Runs:** two of each. The default runs by `tools/appbench.py`; the Ultra runs once by `tools/appbench.py` and once
  against the Nibbler App 0.3.10's own server (64K context, 8 slots, so its reads stop at 64K). Each chart shows each
  test's higher figure of its two runs; each mean is one run's own, the better run's.

## Nibbler 0.4.13: the release package

Server 0.4.13, installed from its release package, the server defaults, by `tools/appbench.py`, one run, in another
session than 0.4.12's: 1M context and 8 slots for every test, then once more with 32 slots for the requests at once.
Every speed change of 0.4.13 is exact: 0.4.12 and 0.4.13 give the same greedy replies, bit for bit. The charts below
keep 0.4.12's runs; where 0.4.13 set a best figure (the C++ rewrite 1,379, the JavaScript new code 258, prose 186),
the comparison with Basalt and llama.cpp uses it.

| Tokens per second | 0.4.12 | 0.4.13 |
|---|---:|---:|
| Writing, mean of the 15 tests | 436 | 433 |
| Rewriting a file | 577-1,358 | 591-1,379 |
| Prose, mean of the 6 tests | 185 | 186 |
| Edits of files shown with `cat -n` line numbers | 538 | 631 |
| Reading a prompt, mean of 4K to 1M tokens | 8,395 | 8,173 |
| 1 / 2 / 4 / 8 requests at once, 8 slots | 267 / 343 / 485 / 641 | 256 / 359 / 484 / 630 |
| 1 / 2 / 4 / 8 / 16 / 32 requests at once, 32 slots | | 222 / 351 / 438 / 612 / 787 / 1,037 |
| First token of a short prompt | 74 ms | 76 ms |

With 16 to 32 requests at once, 0.4.13 verifies the requests' drafts together in rounds of up to 128 rows (before,
each request verified its own 32 rows); with 32 slots each request has less memory for its own buffers, so 1 to 8 at
once write a little less than with 8 slots. The reads are 2.6 % below 0.4.12's, within what a session changes.

## 0.4.14 (its development build)

The installed development build of 0.4.14 (2026-12-24, its exact levers: every speed change gives the same text
as 0.4.13), the Nibbler App's benchmark, one run, with the user's settings: 1M context, 32 slots, every prompt on the
8-bit path (`--prompt-k8-min 0`), prompt chunks of 16,384 tokens, prompt slices of 600 ms. The charts below keep
0.4.12's runs; where this build set a best figure, the comparison with Basalt and llama.cpp uses it.

| Test | Best before | Development build |
|---|---:|---:|
| Writing, mean of the 15 tests | 436 (0.4.12) | **446** |
| Rewriting the C++ file | 1,379 (0.4.13) | **1,382** |
| Editing a file as an agent does, C++ / C# | 575 / 576 | **692** / **585** |
| Writing new code, JavaScript | 258 (0.4.13) | **262** |
| Think, then code, C# / JavaScript | 192 / 203 (0.4.12) | **214** / **228** |
| Prose, mean of the 6 tests | 186 (0.4.13) | **188** |
| Edits of files shown with `cat -n` line numbers | 631 (0.4.13) | 595 |
| Reading a prompt, mean of 4K to 1M tokens | 8,395 (0.4.12) | 8,368 |
| 1 / 2 / 4 / 8 requests at once, 32 slots | 222 / 351 / 438 / 612 (0.4.13) | 265 / 369 / 491 / 641 |
| 16 / 32 requests at once, 32 slots | 787 / 1,037 (0.4.13) | **860** / **1,089** |
| First token of a cached conversation's next turn | 76 ms (0.4.12) | **61 ms** |
| A coding agent's session of five requests | 4.8 s (0.4.12) | **3.8 s** |

- **With 32 slots, 1 to 8 requests at once now write as much as with 8** (0.4.12 with 8 slots: 267 / 343 / 485 /
  641); 0.4.13 with 32 slots wrote 222 to 612.
- **Different requests at once** (each one another coding task, a seed of its own): 276 / 346 / 466 / 588 / 811 /
  1,022 tok/s with 1 / 2 / 4 / 8 / 16 / 32, 5 to 8 % below the same request sent as often.
- **Agent turns:** the later steps' first tokens after 120-258 ms (mean 191 ms), the first step's after 1,428 ms
  (11,536 tokens read).
- The reads (peak 8,943), the cold first tokens (88 ms short, 3,510 ms for 31K tokens) and the line-numbered files
  (mean 958) are within what a session changes, or below the best runs.

## Writing code

```
Writing code, the 15 tests     (█ = 20 tok/s; each test: the server defaults, then Ultra mode)
  C++ new code          default ███████████ 216   60 % drafts
                        Ultra   █████████████ 254   69 % drafts
  C# new code           default █████████████ 268   71 % drafts
                        Ultra   █████████████ 267   68 % drafts
  JS new code           default ████████████ 245   66 % drafts
                        Ultra   ███████████████ 293   69 % drafts
  C++ rewrite file      default ████████████████████████████████████████████████████████████████████ 1,358   86 % drafts
                        Ultra   ████████████████████████████████████████████████████████████████████ 1,366   91 % drafts
  C# rewrite file       default █████████████████████████████ 577   56 % drafts
                        Ultra   ████████████████████████████ 568   56 % drafts
  JS rewrite file       default █████████████████████████████████████ 739   68 % drafts
                        Ultra   ██████████████████████████████████ 685   67 % drafts
  C++ code edit         default ████████████████████████████ 564   69 % drafts
                        Ultra   ████████████████████████████████████ 722   75 % drafts
  C# code edit          default █████████████████████████████ 576   66 % drafts
                        Ultra   ███████████████████████████ 549   68 % drafts
  JS code edit          default ████████████████████████████ 550   56 % drafts
                        Ultra   ███████████████████████████ 547   56 % drafts
  C++ write tests       default █████████████ 264   70 % drafts
                        Ultra   ██████████████ 273   72 % drafts
  C# write tests        default ████████████████ 311   79 % drafts
                        Ultra   █████████████████ 338   84 % drafts
  JS write tests        default ███████████████ 300   76 % drafts
                        Ultra   ████████████████ 324   82 % drafts
  C++ think, then code  default ██████████ 201   58 % drafts
                        Ultra   ████████████ 234   59 % drafts
  C# think, then code   default ██████████ 192   56 % drafts
                        Ultra   ███████████ 227   57 % drafts
  JS think, then code   default ██████████ 203   57 % drafts
                        Ultra   ████████████ 236   63 % drafts
```

- **Mean of the 15 speeds: 436.0 default** (its runs 434.3 and 436.0), **453.3 Ultra** (445.5 and 453.3), +4 %.
  All tokens over their writing time: 286 default, 285 Ultra. Fastest test: rewriting a whole C++ file, 1,358 default
  (941 tokens in 0.7 s, 86 % of the drafts taken), 1,366 Ultra.
- **Ultra pays where the drafter guesses:** new code +18 % in C++ and +20 % in JS (the same in C#), write tests +3 to +9 %, think then code +16 to
  +18 %. Rewrites and edits mostly copy the prompt, and copies are kept either way: within the run-to-run noise there
  (up to 10 % on a test), except the C++ edit, +28 %.

## Writing prose

```
Writing prose, the 6 tests     (█ = 10 tok/s; each test: the server defaults, then Ultra mode)
  Short story    default ██████████████ 144   45 % drafts
                 Ultra   ████████████████ 155   48 % drafts
  Essay          default ███████████████ 148   48 % drafts
                 Ultra   ████████████████ 155   51 % drafts
  Explain        default ████████████████ 157   48 % drafts
                 Ultra   █████████████████ 166   50 % drafts
  Letter         default ████████████████ 163   49 % drafts
                 Ultra   ███████████████████ 194   59 % drafts
  Rewrite prose  default ███████████████████████████████████ 352   75 % drafts
                 Ultra   ██████████████████████████████████████ 375   81 % drafts
  Translate      default ██████████████ 144   44 % drafts
                 Ultra   ███████████████ 145   43 % drafts
```

- **Mean of the 6 speeds: 184.5 default** (184.5 and 184.0), **198.5 Ultra** (198.3 and 198.5), +8 %. All tokens over
  their writing time: 157 default, 168 Ultra.
- **Free prose runs at 144-163 tok/s** by default, slower than new code: the DFlash 2 drafter guesses fewer of the
  next words in prose (44-49 % of its drafts taken). The rewrite copies most of the passage (75 %) and runs at 352.
  Ultra keeps more drafts on every test but the translation (43-59 %, the rewrite 81 %).

## Files with line numbers

```
Files with line numbers, the 10 tests     (█ = 20 tok/s; each test: the server defaults, then Ultra mode)
  Rewrite, cat -n numbers  default ████████████████████████████████████████████████████████████████ 1,289   94 % drafts
                           Ultra   ███████████████████████████████████████████████████████████████ 1,266   94 % drafts
  Rewrite, arrow numbers   default ████████████████████████████████████████████████████████████████ 1,282   94 % drafts
                           Ultra   ███████████████████████████████████████████████████████████████ 1,263   94 % drafts
  Rewrite, colon numbers   default █████████████████████████████████████████████████████████████████ 1,298   94 % drafts
                           Ultra   ████████████████████████████████████████████████████████████████ 1,278   94 % drafts
  Rewrite, bar numbers     default █████████████████████████████████████████████████████████████████ 1,290   94 % drafts
                           Ultra   ███████████████████████████████████████████████████████████████ 1,265   94 % drafts
  Rewrite, no numbers      default ███████████████████████████████████████████████████████████████ 1,256   91 % drafts
                           Ultra   █████████████████████████████████████████████████████████████ 1,228   91 % drafts
  Edit, cat -n numbers     default ███████████████████████████ 538   57 % drafts
                           Ultra   ██████████████████████████ 524   56 % drafts
  Edit, arrow numbers      default ████████████████████████████████████ 721   85 % drafts
                           Ultra   ███████████████████████████████████ 709   85 % drafts
  Edit, colon numbers      default ███████████████████████████████████ 694   73 % drafts
                           Ultra   █████████████████████████████████████ 734   87 % drafts
  Edit, bar numbers        default █████████████████████████████████████ 749   92 % drafts
                           Ultra   █████████████████████████████████████ 731   86 % drafts
  Edit, no numbers         default ██████████████████████████████████ 678   72 % drafts
                           Ultra   █████████████████████████████████ 663   71 % drafts
```

- **Mean of the 10 speeds: 979.6 default** (979.6 and 966.8), **938.4 Ultra** (930.3 and 938.4). A rewrite copies the
  file across its numbers as fast as a file without them (1,282-1,298 against 1,256). Edits run at 678-749, except
  the `cat -n` edit, 538 with 57 % of the drafts taken.
- **Ultra changes little here:** the replies are copies, which the exact test keeps anyway; the differences are within
  the run-to-run noise.

## Prefill

```
Prefill: reading a prompt of source code     (█ = 200 tok/s; each test: the server defaults, then Ultra mode)
  4K tokens    default ███████████████████████████████████████████ 8,511
               Ultra   ██████████████████████████████████████████ 8,484
  8K tokens    default █████████████████████████████████████████████ 9,034
               Ultra   █████████████████████████████████████████████ 9,044
  16K tokens   default ██████████████████████████████████████████████ 9,156
               Ultra   ██████████████████████████████████████████████ 9,155
  32K tokens   default ██████████████████████████████████████████████ 9,114
               Ultra   █████████████████████████████████████████████ 9,098
  64K tokens   default █████████████████████████████████████████████ 9,042
               Ultra   █████████████████████████████████████████████ 9,026
  128K tokens  default ████████████████████████████████████████████ 8,830
               Ultra   ████████████████████████████████████████████ 8,829
  192K tokens  default ███████████████████████████████████████████ 8,524
               Ultra   ██████████████████████████████████████████ 8,309
  256K tokens  default █████████████████████████████████████████ 8,229
               Ultra   █████████████████████████████████████████ 8,234
  512K tokens  default █████████████████████████████████████ 7,329
               Ultra   █████████████████████████████████████ 7,323
  1M tokens    default ███████████████████████████████ 6,188
               Ultra   ███████████████████████████████ 6,213
```

- **Mean of the 10 reads: 8,395 default** (8,395 and 8,149), **8,372 Ultra** (its 1M run). Fastest: **9,156** on the
  16K prompt. A 1M-token prompt (982,089 tokens) is read in 158.7 s, 6,188 tokens a second. Ultra reads as fast: its
  16-bit linear attention state does not slow the prompt.

## Time to first token

| Test | Prompt tokens | Default, ms (two runs) | Ultra, ms (two runs) |
| --- | ---: | ---: | ---: |
| Short prompt, cold | 47 | **74** (74 / 78) | 78 (78 / 86) |
| Next turn, cached (15,448 tokens in the cache) | 23 | **76** (77 / 76) | 73 (73 / 75) |
| Long prompt, cold | 30,771 | **3,441** (3,441 / 3,454) | 3,435 (3,435 / 3,568) |
| Four prompts at once (1K / 4K / 8K / 15K tokens) | 27,960 | **1,415** (1,415 / 1,416) | 1,429 (1,429 / 1,429) |

- The four prompts at once are read shortest first: their first tokens come after 650, 650, 2,180 and 3,290 ms
  (the median is the figure above). The long prompt's 3.4 s is its reading time, 8,900 tokens a second.
- Ultra changes nothing here: it acts on the drafts, after the first token.

## Agent turns

| Step | New / cached prompt tokens | First token, ms: default (two runs) / Ultra | Reply tokens: default / Ultra |
| --- | ---: | ---: | ---: |
| 1: the task | 11,536 / 0 | 1,452 / 1,429 / 1,487 | 29 / 29 / 69 |
| 2: the file read | 1,368 / 11,564 | 285 / 281 / 285 | 614 / 145 / 56 |
| 3: the edit made | 794 / 12,927 | 217 / 181 / 188 | 62 / 256 / 39 |
| 4: a build error | 339 / 13,716 | 121 / 131 / 130 | 90 / 90 / 156 |
| 5: the tests pass | 810 / 14,050 | 193 / 179 / 185 | 96 / 113 / 47 |

- **The first token of each later step comes after 121-285 ms** (mean 204 and 193 ms by default, 197 ms with Ultra):
  each step reads only its new part, the rest of the conversation is in the cache. The first step reads the whole
  11.5K-token system prompt and tool list.
- **The whole session took 4.8 and 5.1 s by default, 4.0 s with Ultra** (Ultra's run at 1M context; 3.7 s in its
  other run). The replies are sampled and differ in length from run to run (the file read wrote 56 to 614 tokens), so
  the session times compare different replies.

## Several requests at once

```
The same request sent N times at once, all tokens together     (█ = 10 tok/s; each test: the server defaults, then Ultra mode)
  1 at once  default ███████████████████████████ 267
             Ultra   ██████████████████████████ 263
  2 at once  default ██████████████████████████████████ 343
             Ultra   ██████████████████████████████████████ 384
  4 at once  default ████████████████████████████████████████████████ 484
             Ultra   ██████████████████████████████████████████████████████ 539
  8 at once  default ████████████████████████████████████████████████████████████████ 636
             Ultra   ██████████████████████████████████████████████████████████████████████ 697
```

- **All requests together:** default 267 / 343 / 484 / 636 with 1 / 2 / 4 / 8, Ultra 263 / 384 / 539 / 697 (+12 % /
  +11 % / +10 % at 2 / 4 / 8). Each of 8 writes 86 tok/s by default and 95 with Ultra; one request alone about 270.
- **16 and 32 at once** (0.4.13, a server with 32 slots, the defaults): 787 and 1,037 tok/s in total, each request
  49 and 32 tok/s; 1 / 2 / 4 / 8 at once 222 / 351 / 438 / 612 on that server. 0.4.14's development build
  (above): 860 and 1,089, each request 58.3 and 38.5 tok/s, and 265 / 369 / 491 / 641 with 1 to 8.
- **Earlier figures with one seed for all:** until the App 0.3.10 every request sent at the same moment carried seed
  42. Identical requests then wrote identical replies in lockstep, which made 2 and 4 at once look faster: 0.4.11
  measured 253 / 458 / 501 / 620 that way. The comparison below keeps those runs, since Basalt and llama.cpp were
  measured the same way.

## Against Basalt 0.8.0 and llama.cpp b13358

"Nibbler RTX Spark" is Nibbler on the Surface Laptop Ultra under Windows, the machine of every number here, with the
server defaults (no Ultra mode); each figure is the higher of the runs of 0.4.11 (the release package by
`tools/appbench.py`, and one by the Nibbler App 0.3.8), 0.4.12, the 0.4.13 release package and 0.4.14's development build
(all above). "Nibbler DGX Spark" is the Linux version on a DGX Spark design, an ASUS Ascent GX10 (GB10, 128 GB): server 0.4.8 built with `build.sh`, DGX OS 7.6.0, driver 580.178.04 / CUDA 13.0, NVIDIA's checkpoint, server defaults with 1M context and 8 slots, the same `tools/appbench.py` tests, one run of each, from three sessions (more machines welcome: [test page](docs/linux-spark-tests.md)); the DGX Spark ran 0.4.8's defaults, without the speed options.

Basalt and llama.cpp ran the app's tests sent by a script ([`tools/appbench.py`](tools/appbench.py): the same prompts, request body and figures as
the app), one test after another, each engine alone on the GPU.

- **Basalt 0.8.0:** its own pack of another NVFP4 checkpoint of the model with the DFlash 2 drafter, 1M context, 8
  requests at once, 8-bit conversation cache.
- **llama.cpp b13358:** NVIDIA's NVFP4 checkpoint converted to GGUF (the experts in its NVFP4 type, the rest BF16),
  the DFlash 2 drafter with 4 tokens, 256K context, its default 4 slots. With the drafter it does not start at 512K or
  more in a 64 GB GPU share, so the 512K read ran without it; the 1M read ran out of GPU memory.

### Writing

```
Writing, mean of the 15 tests             (█ = 10 tok/s)
  llama.cpp          ██████ 64
  Basalt             █████████████████████ 214
  Nibbler RTX Spark  █████████████████████████████████████████████ 446
  Nibbler DGX Spark  █████████████████████████████████ 330

Write new code                            (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          ██████ 57 / 58 / 58
  Basalt             ███████████████▒▒ 149 / 151 / 166
  Nibbler RTX Spark  ████████████████████████▒▒▒ 238 / 268 / 262
  Nibbler DGX Spark  ████████████████████▒▒▒ 198 / 228 / 215

Rewrite a whole file                      (█ = 20 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          ████ 81 / 74 / 77
  Basalt             ███████████████▒▒▒ 358 / 291 / 304
  Nibbler RTX Spark  ██████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 1,382 / 596 / 739
  Nibbler DGX Spark  ██████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 754 / 440 / 494

Edit a file as an agent does              (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          ████████ 81 / 78 / 77
  Basalt             ████████████████████████████▒▒▒ 314 / 284 / 287
  Nibbler RTX Spark  ██████████████████████████████████████████████████████████▒▒▒▒▒▒▒▒▒▒▒ 692 / 585 / 589
  Nibbler DGX Spark  ██████████████████████████████████████████████▒▒▒▒ 499 / 457 / 481

Write tests                               (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          █████▒▒ 51 / 66 / 61
  Basalt             ████████████████▒▒▒▒▒ 161 / 206 / 204
  Nibbler RTX Spark  ██████████████████████████▒▒▒▒▒ 264 / 311 / 300
  Nibbler DGX Spark  ████████████████████▒▒▒▒▒▒ 202 / 260 / 260

Think, then code                          (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          █████ 51 / 50 / 46
  Basalt             ██████████▒▒ 119 / 99 / 110
  Nibbler RTX Spark  ████████████████████▒▒▒ 205 / 214 / 228
  Nibbler DGX Spark  ███████████████▒ 163 / 155 / 148
```

All tokens over their writing time: Nibbler 286, Basalt 152, llama.cpp 57. With Ultra mode Nibbler's mean is 453.

### Prose

Writing text that is not code: Basalt and llama.cpp with [`tools/prosebench.py`](tools/prosebench.py) (the same tests
and request body), in one session, two runs each, the mean of their two. Nibbler's number for each test is its best
single run, of 0.4.2's two, 0.4.11's three, 0.4.12's two, 0.4.13's one and 0.4.14's one (the App's
benchmark); its mean of the 6 is the best run's own (187.7, 0.4.14).

```
Prose, mean of the 6 tests                (█ = 5 tok/s)
  llama.cpp          ██████████ 48
  Basalt             █████████████████████ 103
  Nibbler RTX Spark  ██████████████████████████████████████ 188
  Nibbler DGX Spark  ██████████████████████████████ 152

Prose, each test                          (█ = 5 tok/s)
  Short story, ~800 words
    llama.cpp          ████████ 40
    Basalt             █████████████████ 83
    Nibbler RTX Spark  █████████████████████████████ 147
    Nibbler DGX Spark  ███████████████████████ 114
  Essay, ~800 words
    llama.cpp          █████████ 43
    Basalt             █████████████████ 86
    Nibbler RTX Spark  ██████████████████████████████ 150
    Nibbler DGX Spark  ███████████████████████ 117
  Explain a fridge to a 14-year-old
    llama.cpp          ████████ 42
    Basalt             ██████████████████ 91
    Nibbler RTX Spark  ████████████████████████████████ 158
    Nibbler DGX Spark  ███████████████████████████ 133
  Letter to a landlord
    llama.cpp          ██████████ 48
    Basalt             ██████████████████ 91
    Nibbler RTX Spark  ████████████████████████████████████ 179
    Nibbler DGX Spark  ███████████████████████████ 135
  Rewrite a passage in the present tense
    llama.cpp          ███████████████ 76
    Basalt             ██████████████████████████████████████ 189
    Nibbler RTX Spark  ███████████████████████████████████████████████████████████████████████ 357
    Nibbler DGX Spark  █████████████████████████████████████████████████████████████ 304
  Translate a passage into German
    llama.cpp          ████████ 41
    Basalt             ███████████████ 77
    Nibbler RTX Spark  █████████████████████████████ 144
    Nibbler DGX Spark  █████████████████████ 106
```

- **All tokens over their writing time:** Nibbler 157 (0.4.12), Basalt 89, llama.cpp 44.
- **Prose is slower than code for every engine:** the drafter guesses fewer of the next words. Nibbler's drafts were
  taken 44-49 % of the time on free prose (75 % on the rewrite), Basalt's 40-54 % (73 %), llama.cpp's 16-24 % (54 %).
  Nibbler is 1.7 to 2.0 times as fast as Basalt in every test and 3.4 to 4.7 times as fast as llama.cpp.
- **Run to run:** the two runs of a test differed by up to 13 %, except Basalt's rewrite, 226 and 152. The answers
  differ from run to run (sampled at temperature 1), and so does their length.

### Prefill (reading the prompt)

```
Prefill: reading a prompt of source code  (█ = 200 tok/s)
  4K
    llama.cpp          ████████████ 2,444
    Basalt             ██████████████████████████████████████ 7,571
    Nibbler RTX Spark  ███████████████████████████████████████████ 8,511
    Nibbler DGX Spark  █████████████████████████████ 5,789
  8K
    llama.cpp          ████████████ 2,408
    Basalt             ██████████████████████████████████████████ 8,348
    Nibbler RTX Spark  █████████████████████████████████████████████ 9,040
    Nibbler DGX Spark  █████████████████████████████████ 6,667
  16K
    llama.cpp          █████████████ 2,584
    Basalt             █████████████████████████████████████ 7,426
    Nibbler RTX Spark  ██████████████████████████████████████████████ 9,170
    Nibbler DGX Spark  █████████████████████████████████ 6,516
  32K
    llama.cpp          █████████████ 2,547
    Basalt             ████████████████████████████████████ 7,198
    Nibbler RTX Spark  ██████████████████████████████████████████████ 9,114
    Nibbler DGX Spark  ████████████████████████████████ 6,473
  64K
    llama.cpp          ████████████ 2,498
    Basalt             ███████████████████████████████████████ 7,764
    Nibbler RTX Spark  █████████████████████████████████████████████ 9,042
    Nibbler DGX Spark  ████████████████████████████████ 6,416
  128K
    llama.cpp          ███████████ 2,279
    Basalt             █████████████████████████████████████ 7,301
    Nibbler RTX Spark  ████████████████████████████████████████████ 8,862
    Nibbler DGX Spark  ████████████████████████████████ 6,332
  192K
    llama.cpp          ███████████ 2,199
    Basalt             ███████████████████████████████████ 6,988
    Nibbler RTX Spark  ███████████████████████████████████████████ 8,566
    Nibbler DGX Spark  ███████████████████████████████ 6,183
  256K
    llama.cpp          ██████████ 2,000
    Basalt             █████████████████████████████████ 6,665
    Nibbler RTX Spark  █████████████████████████████████████████ 8,287
    Nibbler DGX Spark  ██████████████████████████████ 6,066
  512K
    llama.cpp          ████████ 1,623 (no drafter)
    Basalt             ███████████████████████████ 5,469
    Nibbler RTX Spark  █████████████████████████████████████ 7,329
    Nibbler DGX Spark  ████████████████████████████ 5,644
  1M
    llama.cpp          out of GPU memory
    Basalt             ████████████████████ 4,051
    Nibbler RTX Spark  ███████████████████████████████ 6,214
    Nibbler DGX Spark  █████████████████████████ 4,946
```

### Requests at once

All three with one seed for every request (see above): Nibbler RTX Spark is 0.4.11's run 2.

```
The same request sent N times at once, all tokens together  (█ = 20 tok/s)
  1 at once
    llama.cpp          ██ 49                                ~56 tok/s each
    Basalt             ████████ 155                         ~159 tok/s each
    Nibbler RTX Spark  █████████████ 262                    ~264 tok/s each
    Nibbler DGX Spark  ███████████ 229                      ~231 tok/s each
  2 at once
    llama.cpp          ████ 89                              ~47 tok/s each
    Basalt             █████████████ 257                    ~129 tok/s each
    Nibbler RTX Spark  ███████████████████████ 458          ~232 tok/s each
    Nibbler DGX Spark  ███████████████████ 389              ~197 tok/s each
  4 at once
    llama.cpp          ███████ 138                          ~36 tok/s each
    Basalt             ██████████████████ 370               ~93 tok/s each
    Nibbler RTX Spark  █████████████████████████ 501        ~130 tok/s each
    Nibbler DGX Spark  ██████████████████████ 445           ~114 tok/s each
  8 at once
    llama.cpp          ███████ 134                          ~35 tok/s each (4 slots: the other 4 wait)
    Basalt             ████████████████████████ 481         ~61 tok/s each (8 slots)
    Nibbler RTX Spark  ███████████████████████████████ 620  ~83 tok/s each (8 slots)
    Nibbler DGX Spark  ██████████████████████████ 525       ~73 tok/s each (8 slots)
```

The number after each bar is all requests together; "each" is what one request writes on its own, the speed
an agent's helper sees. With a seed of its own for every request, 0.4.12 writes 636 with 8 at once by default and 697
with Ultra mode; 0.4.14 641 on a server with 32 slots.

## In short

- **Writing:** Nibbler is faster than both in every test, 1.5 to 3.9 times as fast as Basalt and 3.8 to 17 times as
  fast as llama.cpp. Ultra mode adds 4 % on average, up to 20 % on new code and 18 % on think-then-code.
- **Prose:** Nibbler 188 tok/s on average over the 6 tests (199 with Ultra), Basalt 103, llama.cpp 48: 1.7 to 2.0
  times Basalt's speed and 3.4 to 4.7 times llama.cpp's in every test.
- **Prefill:** Nibbler reads faster than Basalt at all ten lengths: by 8 to 17 % at 4K, 8K and 64K, by 21 to 27 % at
  16K, 32K and from 128K to 256K, by 34 % at 512K and by 53 % at 1M (6,214 against 4,051 tokens a second). They were
  measured in different sessions, and a few percent is what a session changes. Both read about three times as fast
  as llama.cpp or more; llama.cpp cannot hold a 1M-token prompt here.
- **Requests at once:** Nibbler writes the most at every count, 620 tok/s with 8 against Basalt's 481 and llama.cpp's
  134 (one seed for all); with a seed for each request 636, and 697 with Ultra mode. With 32 slots, 1,089 tok/s with
  32 requests at once (0.4.14; 0.4.13: 1,037).
- **First token and agents:** 74 ms for a short prompt, 61 ms for the next turn of a cached conversation (0.4.14;
  0.4.12: 76), about 190-200 ms for each later step of an agent's session, which
  took 3.8 s in all.
