# Benchmarks

The full numbers behind the [README's Speed section](README.md#speed), measured on one machine: the Surface Laptop
Ultra with the NVIDIA RTX Spark N1X (128 GB, 64 GB of it given to the GPU), Windows 11 on Arm, with nothing else
running. Every engine runs the same model, Qwen4-35B-A3B with its experts in NVIDIA's 4-bit NVFP4, and the same tests.
All speeds are tokens per second. How close each engine's output is to Qwen's original BF16 model (KL divergence,
same top token, perplexity): [Accuracy against the original BF16 model](README.md#accuracy-against-the-original-bf16-model).

## The tests

The Nibbler App's benchmark (its *Benchmark* page) sends real coding-agent requests:

- **Writing:** new code, rewriting a whole file, an agent's edit (a few changes, then the whole file back), writing
  tests for code it was given, and thinking before coding, each in C++, C# and JavaScript (15 tests);
- **Prefill (reading the prompt):** a prompt of source code at every context length the app offers (97 % of 4K, 8K, 16K, 32K, 64K, 128K,
  192K, 256K, 512K and 1M tokens), then a one-word answer;
- **At once:** the C# new-code request sent 1, 2, 4 and 8 times at the same moment.

**Prose** (not code) is a second test by script, [`tools/prosebench.py`](tools/prosebench.py), with the app's request
body and thinking off: a short story, an essay, an explanation for a 14-year-old and a letter (about 400-800 words
each), a passage rewritten in the present tense and the same passage translated into German.

Every request uses seed 42 with the prompt cache off, and every reading prompt starts with a fresh mark, so no engine
answers from a cache. The speeds are each server's own timings where it reports them. "Average" is the mean of the 15
writing tests' speeds; "peak" is the fastest test. How the numbers are judged (noise, A B B A runs):
[How it is measured](README.md#how-it-is-measured).

## Nibbler 0.4.2: writing code

2026-12-17, server 0.4.2 (commit 37437a8), the user's run of the Nibbler App's benchmark.

```
Nibbler 0.4.2, the 15 writing tests       (█ = 20 tok/s)
  C++ new code          ███████████ 224
  C# new code           █████████████ 257
  JS new code           █████████████ 254
  C++ rewrite file      ██████████████████████████████████████████████████████████████ 1,249
  C# rewrite file       ████████████████████████████ 563
  JS rewrite file       ██████████████████████████████ 603
  C++ code edit         █████████████████████████████ 575
  C# code edit          ███████████████████████████ 543
  JS code edit          ████████████████████████████ 560
  C++ write tests       ████████████ 235
  C# write tests        ██████████████ 287
  JS write tests        ██████████████ 289
  C++ think, then code  █████████ 176
  C# think, then code   █████████ 174
  JS think, then code   █████████ 182
```

- **Mean of the 15 speeds: 411.4.** All 28,757 tokens over their 112.6 s of writing: 255. Peak: **1,249.1**, rewriting a whole C++ file.
- **Settings:** 128K context, 4 slots, the 8-bit prompt path (chunks of 16,384 tokens) with the chunked GDN scan and
  the two-term 4-bit experts (on by default since 0.4.2), wide copy rounds at 128 rows, the 16-bit index copy
  (Key16). Rewrites and edits gain from wide copy rounds; the other tests never take a wide pass.
- **Drafts taken:** 59-88 % on rewrites and edits, 61-81 % on new code and tests, 47-50 % on the think tests.

## Nibbler 0.4.2: prefill

Prefill is reading the prompt before the first token is written: an agent's whole conversation, a file, a long
document. 2026-12-17, server 0.4.2 (commit 37437a8), the user's run of the Nibbler App's benchmark.

```
Nibbler 0.4.2, prefill: reading a prompt of source code     (█ = 200 tok/s)
  4K tokens    ██████████████████████████████████████ 7,688
  8K tokens    ████████████████████████████████████████ 8,020
  16K tokens   ████████████████████████████████████████ 8,047
  32K tokens   ███████████████████████████████████████ 7,867
  64K tokens   ███████████████████████████████████████ 7,783
  128K tokens  ████████████████████████████████████ 7,247
  192K tokens  █████████████████████████████████ 6,618
  256K tokens  ███████████████████████████████ 6,242
  512K tokens  █████████████████████████████ 5,875
  1M tokens    █████████████████████████ 5,093
```

- **Mean of the 10 reads: 7,048.** Fastest: **8,047** on the 16K prompt. A 1M-token prompt (982,090 tokens) is read
  in 192.9 s, 5,093 tokens a second.
- **Settings:** 1M context, 4 slots, the 8-bit conversation cache (kv8), the 8-bit prompt path for every prompt
  (chunks of 16,384 tokens) with its options (16-bit streams, the chunked GDN scan, the two-term 4-bit experts, 16-bit
  attention), wide copy rounds at 128, Key16, a snapshot every 8,192 tokens.

## Nibbler 0.4.2: several requests at once

The C# new-code request sent 1, 2, 4 and 8 times at the same moment, as an agent with helpers sends them. 2026-12-17,
server 0.4.2, the user's run of the Nibbler App's benchmark, with the prefill run's settings and 8 slots (the
server's default).

```
Nibbler 0.4.2, the same request sent N times at once        (█ = 20 tok/s)
  1 at once  █████████████ 262                    ~264 tok/s each
  2 at once  █████████████████████ 419            ~210 tok/s each
  4 at once  ███████████████████████ 466          ~121 tok/s each
  8 at once  █████████████████████████████ 572    ~76 tok/s each
```

- **All requests together:** 262 with 1, 419 with 2, 466 with 4, 572 with 8 (peak 662). Each of 8 writes 75.6 tok/s.

## Nibbler 0.4.2: prose

Writing text that is not code, one request at a time, thinking off, with [`tools/prosebench.py`](tools/prosebench.py).
2026-12-17, server 0.4.2 with the prefill run's settings and 8 slots, two runs.

```
Nibbler 0.4.2, the 6 prose tests, mean of 2 runs    (█ = 10 tok/s)
                                                              run 1 / 2   tokens          drafts taken
  Short story          ██████████████ 139                     140 / 137   1,189 / 1,175   47 / 37 %
  Essay                ██████████████ 139                     135 / 143   1,041 / 928     43 / 43 %
  Explain a fridge     ███████████████ 146                    147 / 145   738 / 741       38 / 40 %
  Letter               ████████████████ 160                   150 / 169   507 / 474       41 / 44 %
  Rewrite, present     █████████████████████████████████ 334  331 / 338   312 / 312       73 / 76 %
  Translate to German  █████████████ 128                      129 / 126   387 / 392       34 / 35 %
  Mean of the 6        █████████████████ 174                  172 / 176
```

- **Mean of the 6 speeds: 174.2.** All tokens over their writing time: 147.6 (146.2 and 149.1). Speeds from the
  server's own timings. No answer reached its limit (800 tokens for the letter, 1,000 for the explanation, 1,200 for
  the others); the longest, the story, took 8.6 s.
- **Free prose runs at 128-160 tok/s,** slower than new code (224-264): the DFlash 2 drafter guesses fewer of the next
  words in prose (34-47 % of its drafts taken). The rewrite copies most of the passage, so most drafts are taken
  (73-76 %) and it runs at 334 tok/s.
- **The answers differ from run to run** (sampled at temperature 1), so their lengths do too. Three earlier runs the
  same day were within 6 % of these means on every test but one, where the rewrite ran on to its limit (1,200 tokens,
  270 tok/s).

In the charts below, Nibbler's numbers are these runs.

## Against Basalt 0.8.0 and llama.cpp b13358

2026-12-17. The app's tests sent by a script ([`tools/appbench.py`](tools/appbench.py): the same prompts, request body and figures as the app),
one test after another, each engine alone on the GPU.

- **Basalt 0.8.0:** its own pack of RadixArk's NVFP4 checkpoint with the DFlash 2 drafter, 1M context, 8 requests at
  once, 8-bit conversation cache.
- **llama.cpp b13358:** NVIDIA's NVFP4 checkpoint converted to GGUF (the experts in its NVFP4 type, the rest BF16),
  the DFlash 2 drafter with 4 tokens, 256K context, its default 4 slots. With the drafter it does not start at 512K or
  more in a 64 GB GPU share, so the 512K read ran without it; the 1M read ran out of GPU memory.

### Writing

```
Writing, mean of the 15 tests             (█ = 10 tok/s)
  llama.cpp  ██████ 64
  Basalt     █████████████████████ 214
  Nibbler    █████████████████████████████████████████ 411

Write new code                            (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp  ██████ 57 / 58 / 58
  Basalt     ███████████████▒▒ 149 / 151 / 166
  Nibbler    ██████████████████████▒▒▒▒ 224 / 257 / 254

Rewrite a whole file                      (█ = 20 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp  ████ 81 / 74 / 77
  Basalt     ███████████████▒▒▒ 358 / 291 / 304
  Nibbler    ████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 1,249 / 563 / 603

Edit a file as an agent does              (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp  ████████ 81 / 78 / 77
  Basalt     ████████████████████████████▒▒▒ 314 / 284 / 287
  Nibbler    ██████████████████████████████████████████████████████▒▒▒▒ 575 / 543 / 560

Write tests                               (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp  █████▒▒ 51 / 66 / 61
  Basalt     ████████████████▒▒▒▒▒ 161 / 206 / 204
  Nibbler    ███████████████████████▒▒▒▒▒▒ 235 / 287 / 289

Think, then code                          (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp  █████ 51 / 50 / 46
  Basalt     ██████████▒▒ 119 / 99 / 110
  Nibbler    █████████████████▒ 176 / 174 / 182
```

All tokens over their writing time: Nibbler 255, Basalt 152, llama.cpp 57.

### Prose

Writing text that is not code, with [`tools/prosebench.py`](tools/prosebench.py). 2026-12-17, the same session for
all three engines and the settings above (Nibbler 0.4.2 with the prefill run's settings and 8 slots); each number is
the mean of two runs.

```
Prose, mean of the 6 tests                (█ = 5 tok/s)
  llama.cpp  ██████████ 48
  Basalt     █████████████████████ 103
  Nibbler    ███████████████████████████████████ 174

Prose, each test                          (█ = 5 tok/s)
  Short story, ~800 words
    llama.cpp  ████████ 40
    Basalt     █████████████████ 83
    Nibbler    ████████████████████████████ 139
  Essay, ~800 words
    llama.cpp  █████████ 43
    Basalt     █████████████████ 86
    Nibbler    ████████████████████████████ 139
  Explain a fridge to a 14-year-old
    llama.cpp  ████████ 42
    Basalt     ██████████████████ 91
    Nibbler    █████████████████████████████ 146
  Letter to a landlord
    llama.cpp  ██████████ 48
    Basalt     ██████████████████ 91
    Nibbler    ████████████████████████████████ 160
  Rewrite a passage in the present tense
    llama.cpp  ███████████████ 76
    Basalt     ██████████████████████████████████████ 189
    Nibbler    ███████████████████████████████████████████████████████████████████ 334
  Translate a passage into German
    llama.cpp  ████████ 41
    Basalt     ███████████████ 77
    Nibbler    ██████████████████████████ 128
```

- **All tokens over their writing time:** Nibbler 148, Basalt 89, llama.cpp 44.
- **Prose is slower than code for every engine:** the drafter guesses fewer of the next words. Nibbler's drafts were
  taken 34-43 % of the time on free prose (74 % on the rewrite), Basalt's 40-54 % (73 %), llama.cpp's 16-24 % (54 %).
  Nibbler is still 1.6 to 1.8 times as fast as Basalt in every test and 3.1 to 4.4 times as fast as llama.cpp.
- **Run to run:** the two runs of a test differed by up to 13 % (Nibbler's letter, 150 and 169), except Basalt's
  rewrite, 226 and 152. The answers differ from run to run (sampled at temperature 1), and so does their length.

### Prefill (reading the prompt)

```
Prefill: reading a prompt of source code  (█ = 200 tok/s)
  4K
    llama.cpp  ████████████ 2,444
    Basalt     ██████████████████████████████████████ 7,571
    Nibbler    ██████████████████████████████████████ 7,688
  8K
    llama.cpp  ████████████ 2,408
    Basalt     ██████████████████████████████████████████ 8,348
    Nibbler    ████████████████████████████████████████ 8,020
  16K
    llama.cpp  █████████████ 2,584
    Basalt     █████████████████████████████████████ 7,426
    Nibbler    ████████████████████████████████████████ 8,047
  32K
    llama.cpp  █████████████ 2,547
    Basalt     ████████████████████████████████████ 7,198
    Nibbler    ███████████████████████████████████████ 7,867
  64K
    llama.cpp  ████████████ 2,498
    Basalt     ███████████████████████████████████████ 7,764
    Nibbler    ███████████████████████████████████████ 7,783
  128K
    llama.cpp  ███████████ 2,279
    Basalt     █████████████████████████████████████ 7,301
    Nibbler    ████████████████████████████████████ 7,247
  192K
    llama.cpp  ███████████ 2,199
    Basalt     ███████████████████████████████████ 6,988
    Nibbler    █████████████████████████████████ 6,618
  256K
    llama.cpp  ██████████ 2,000
    Basalt     █████████████████████████████████ 6,665
    Nibbler    ███████████████████████████████ 6,242
  512K
    llama.cpp  ████████ 1,623 (no drafter)
    Basalt     ███████████████████████████ 5,469
    Nibbler    █████████████████████████████ 5,875
  1M
    llama.cpp  out of GPU memory
    Basalt     ████████████████████ 4,051
    Nibbler    █████████████████████████ 5,093
```

### Requests at once

```
The same request sent N times at once, all tokens together  (█ = 20 tok/s)
  1 at once
    llama.cpp  ██ 49                                ~56 tok/s each
    Basalt     ████████ 155                         ~159 tok/s each
    Nibbler    █████████████ 262                    ~264 tok/s each
  2 at once
    llama.cpp  ████ 89                              ~47 tok/s each
    Basalt     █████████████ 257                    ~129 tok/s each
    Nibbler    █████████████████████ 419            ~210 tok/s each
  4 at once
    llama.cpp  ███████ 138                          ~36 tok/s each
    Basalt     ██████████████████ 370               ~93 tok/s each
    Nibbler    ███████████████████████ 466          ~121 tok/s each
  8 at once
    llama.cpp  ███████ 134                          ~35 tok/s each (4 slots: the other 4 wait)
    Basalt     ████████████████████████ 481         ~61 tok/s each (8 slots)
    Nibbler    █████████████████████████████ 572    ~76 tok/s each (8 slots)
```

The number after each bar is all requests together; "each" is what one request writes on its own, the speed
an agent's helper sees.

## In short

- **Writing:** Nibbler is faster than both in every test, 1.4 to 3.5 times as fast as Basalt and 3.4 to 15 times as
  fast as llama.cpp.
- **Prose:** Nibbler 174 tok/s on average over the 6 tests, Basalt 103, llama.cpp 48: 1.6 to 1.8 times Basalt's speed
  and 3.1 to 4.4 times llama.cpp's in every test.
- **Prefill:** Nibbler and Basalt are close. Nibbler is faster at 4K, 16K to 64K and from 512K up (at 1M 5,093
  against 4,051 tokens a second, a quarter faster); Basalt at 8K and 128K to 256K. Both read about three times as fast
  as llama.cpp, which cannot hold a 1M-token prompt here.
- **Requests at once:** Nibbler writes the most at every count, 572 tok/s with 8 against Basalt's 481 and llama.cpp's
  134.

## DGX Spark (GB10, Linux)

A separate machine, so a separate section: every number above is the Surface laptop's. These are the
[Linux build](README.md#linux-dgx-spark) of Nibbler 0.4.2 (the port of commit 1a6b9b8) on one DGX Spark, 2026-12-18.

**Conditions:**
- DGX OS, NVIDIA driver 620.73.04.
- Build and run in the `linux/Dockerfile` image (CUDA 13.5.1, GCC 15).
- NVIDIA's checkpoint with DFlash 2 and the public dense_w4 file, as the installer sets them up.
- The same tests as above: `tools/appbench.py` with the Nibbler App's prompts, and `tools/prosebench.py`.
- The same server options as the laptop's runs (`linux/bench.sh`). Each configuration ran twice, in a fresh server,
  with nothing else on the GPU.
- The GPU held 2,184 MHz in every run (lowest sample 2,177) at 31 W writing and 61 W prefill, at most 75 °C.
- Ratio = Spark / laptop.

**Writing code:** speed options (`--ctx 131072 --slots 4 --prompt-chunk 16384 --prompt-gdnc --copy-wide 128 --qsa-key16`).

| Test | Laptop | Spark, run 1 / 2 | Ratio |
| --- | ---: | ---: | ---: |
| C++ new code | 224 | 173 / 181 | 0.79 |
| C# new code | 257 | 251 / 253 | 0.98 |
| JS new code | 254 | 217 / 217 | 0.85 |
| C++ rewrite file | 1,249 | 1,183 / 1,165 | 0.94 |
| C# rewrite file | 563 | 504 / 510 | 0.90 |
| JS rewrite file | 603 | 580 / 581 | 0.96 |
| C++ code edit | 575 | 585 / 589 | 1.02 |
| C# code edit | 543 | 550 / 553 | 1.02 |
| JS code edit | 560 | 584 / 583 | 1.04 |
| C++ write tests | 235 | 220 / 221 | 0.94 |
| C# write tests | 287 | 276 / 277 | 0.96 |
| JS write tests | 289 | 276 / 277 | 0.96 |
| C++ think, then code | 176 | 171 / 172 | 0.97 |
| C# think, then code | 174 | 159 / 173 | 0.96 |
| JS think, then code | 182 | 175 / 177 | 0.97 |
| **Average** | **411** | **394 / 395** | **0.96** |

With the server defaults (`--ctx 196608 --slots 8`) the average was 345 / 345 against the laptop's 377 (0.92).

**Prefill:** speed options (`--ctx 1048576 --slots 4 --kv8 --prompt-k8-min 0 --prompt-chunk 16384 --prompt-r16
--prompt-gdnc --prompt-a16 --copy-wide 128 --qsa-key16 --snap-stride 8192`).

| Prompt | 4K | 8K | 16K | 32K | 64K | 128K | 192K | 256K | 512K | 1M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Laptop | 7,688 | 8,020 | 8,047 | 7,867 | 7,783 | 7,247 | 6,618 | 6,242 | 5,875 | 5,093 |
| Spark, mean of 2 | 6,885 | 7,275 | 7,360 | 7,312 | 7,231 | 7,146 | 7,032 | 6,939 | 6,530 | 5,740 |
| Ratio | 0.90 | 0.91 | 0.91 | 0.93 | 0.93 | 0.99 | 1.06 | 1.11 | 1.11 | 1.13 |

The two runs were within 0.7 % of each other at every length.

**At once:** the prefill options with `--slots 8`, all requests together.

| Requests | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Laptop | 262 | 419 | 466 | 572 |
| Spark, run 1 / 2 | 182 / 211 | 414 / 416 | 461 / 462 | 571 / 570 |

With the server defaults, one request alone wrote 249 / 250 (laptop 256).

**Prose:** `tools/prosebench.py`, the same options as at once. The average was 160 against the laptop's 174 (0.92).
Every test was between 0.89 and 0.96.

**Why the Spark writes a little slower and reads long prompts faster:**
- **Writing is bound by memory bandwidth:** every token streams the active weights
  ([Bytes decide the speed](README.md#bytes-decide-the-speed)).
  - The repo's own kernel test (`kern_moe_tests`, SPEED lines, N = 1-32) streams expert weights at 251-260 GB/s on
    the Spark, against the 272-297 GB/s measured on the laptop: about 8 % less.
  - That matches the writing ratio of 0.92-0.96.
  - The tests that fall further behind (C++ and JS new code) are the ones where the drafter's guesses were taken less
    often (52 % and 62 %). Why those two take fewer drafts on the Spark is not known yet.
- **Long prompts are bound by compute:** the Spark holds its clock without a laptop's power and heat limits, and from
  192K up it reads faster.
