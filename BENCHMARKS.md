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

## Nibbler 0.4.2 and 0.4.11: writing code

The user's runs of the Nibbler App's benchmark: server 0.4.2 with its speed options, and server 0.4.11 with the
server defaults (which hold those options since 0.4.9), run twice: by the App, and from its release package by
[`tools/appbench.py`](tools/appbench.py) (the app's tests by script). The 0.4.11 column on the right has the higher of
its two runs for each test, the chart the higher of 0.4.2 and 0.4.11.

```
Nibbler, the 15 writing tests, the higher of two runs     (█ = 20 tok/s)
                                                                                                 0.4.2 / 0.4.11
  C++ new code          ████████████ 238                                                         224 / 238
  C# new code           █████████████ 257                                                        257 / 257
  JS new code           █████████████ 254                                                        254 / 249
  C++ rewrite file      █████████████████████████████████████████████████████████████████ 1,305  1,249 / 1,305
  C# rewrite file       ██████████████████████████████ 596                                       563 / 596
  JS rewrite file       ████████████████████████████████ 633                                     603 / 633
  C++ code edit         █████████████████████████████ 575                                        575 / 510
  C# code edit          ████████████████████████████ 562                                         543 / 562
  JS code edit          █████████████████████████████ 589                                        560 / 589
  C++ write tests       █████████████ 257                                                        235 / 257
  C# write tests        ███████████████ 301                                                      287 / 301
  JS write tests        ██████████████ 289                                                       289 / 285
  C++ think, then code  ██████████ 205                                                           176 / 205
  C# think, then code   █████████ 181                                                            174 / 181
  JS think, then code   █████████ 188                                                            182 / 188
```

- **Mean of the 15 speeds: 423.1** (0.4.11, its release package's run; its App run: 409.8; 0.4.2: 411.4). Each mean
  is one run's own; the chart's higher figures are not averaged. All 29,076 tokens of the 423.1 run over their
  109.8 s of writing: 265 (0.4.2: 28,757 tokens in 112.6 s, 255). Fastest test: **1,304.6**, rewriting a whole C++
  file (0.4.11, the release package's run: 941 tokens in 0.9 s, 88 % of the drafts taken; its App run: 1,264.7 in
  the full run, 1,278.3 in a run of that test alone; 0.4.2: 1,249.1).
- **Settings of the 0.4.2 run:** 128K context, 4 slots, the 8-bit prompt path (chunks of 16,384 tokens) with the
  chunked GDN scan and the two-term 4-bit experts (on by default since 0.4.2), wide copy rounds at 128 rows, the
  16-bit index copy (Key16). Rewrites and edits gain from wide copy rounds; the other tests never take a wide pass.
  Drafts taken: 59-88 % on rewrites and edits, 61-81 % on new code and tests, 47-50 % on the think tests.
- **Settings of the 0.4.11 runs:** 1M context, 8 slots, the server defaults (the options above, the 8-bit
  conversation cache, the prompt options that passed the quality gate); one run by the Nibbler App 0.3.8, one of the
  release package as installed from its zip, by `tools/appbench.py`. 0.4.11 adds faster prompt kernels; writing runs
  as in 0.4.2, within the run-to-run noise (the two 0.4.11 runs differ by up to 11 % on a test).

## Nibbler 0.4.11: prefill

Prefill is reading the prompt before the first token is written: an agent's whole conversation, a file, a long
document. Server 0.4.11 (faster prompt kernels), two runs: run 1 by the Nibbler App 0.3.8, run 2 of the release
package by [`tools/appbench.py`](tools/appbench.py). The chart shows the higher of the two at each length; the column
on the right has both.

```
Nibbler 0.4.11, prefill: reading a prompt of source code, the higher of two runs    (█ = 200 tok/s)
                                                                     run 1 / run 2
  4K tokens    ██████████████████████████████████████████ 8,490      8,357 / 8,490
  8K tokens    █████████████████████████████████████████████ 9,040   8,072 / 9,040
  16K tokens   ██████████████████████████████████████████████ 9,170  8,229 / 9,170
  32K tokens   █████████████████████████████████████████████ 9,090   8,878 / 9,090
  64K tokens   ████████████████████████████████████████████ 8,858    8,858 / 8,196
  128K tokens  ████████████████████████████████████████████ 8,862    8,233 / 8,862
  192K tokens  ███████████████████████████████████████████ 8,566     7,814 / 8,566
  256K tokens  █████████████████████████████████████████ 8,287       7,308 / 8,287
  512K tokens  ████████████████████████████████████ 7,283            6,856 / 7,283
  1M tokens    ███████████████████████████████ 6,214                 5,942 / 6,214
```

- **Mean of the 10 reads: 8,320** (run 2; run 1: 7,855). Each mean is one run's own. Fastest test and peak:
  **9,170** on the 16K prompt (run 2; run 1's fastest test 8,878 on the 32K prompt, its peak 9,042 inside the 64K
  read, which the app shows as the prefill peak). A 1M-token prompt (982,088 tokens) is read in 158.1 s, 6,214
  tokens a second (run 1: 165.3 s, 5,942).
- **Settings:** 1M context, 8 slots, the server defaults: the 8-bit conversation cache (kv8), the 8-bit prompt path
  with the options that passed the quality gate (16-bit streams, the faster hyper-connection kernels, the chunked GDN
  scan, the two-term 4-bit experts, 16-bit attention), wide copy rounds at 128, Key16, a snapshot every 8,192 tokens.
- **Against 0.4.3** (below): run 2 is 11.6 % faster in the mean (8,320 against 7,454; run 1: 5.4 %), and the higher
  of the two runs is 7.6 to 20.9 % faster at every length. Elsewhere on this page each length takes the higher of the
  0.4.11 runs: 64K from run 1, the rest from run 2.

## Nibbler 0.4.3: prefill

Prefill is reading the prompt before the first token is written: an agent's whole conversation, a file, a long
document. Server 0.4.3 (0.4.2 plus `--prompt-hc2`, the faster hyper-connection kernels for prompt chunks, an option
new in 0.4.3), the user's run of the Nibbler App's benchmark.

```
Nibbler 0.4.3, prefill: reading a prompt of source code     (█ = 200 tok/s)
  4K tokens    ███████████████████████████████████████ 7,889
  8K tokens    █████████████████████████████████████████ 8,246
  16K tokens   ██████████████████████████████████████████ 8,382
  32K tokens   █████████████████████████████████████████ 8,298
  64K tokens   █████████████████████████████████████████ 8,139
  128K tokens  ██████████████████████████████████████ 7,614
  192K tokens  ████████████████████████████████████ 7,179
  256K tokens  ██████████████████████████████████ 6,852
  512K tokens  ████████████████████████████████ 6,359
  1M tokens    ████████████████████████████ 5,582
```

- **Mean of the 10 reads: 7,454.** Fastest: **8,382** on the 16K prompt. A 1M-token prompt (982,090 tokens) is read
  in 176.0 s, 5,582 tokens a second.
- **Settings:** 1M context, 8 slots, the 8-bit conversation cache (kv8), the 8-bit prompt path for every prompt
  (chunks of 16,384 tokens) with its options (16-bit streams, the faster hyper-connection kernels, the chunked GDN
  scan, the two-term 4-bit experts, 16-bit attention), wide copy rounds at 128, Key16, a snapshot every 8,192 tokens.
  Since 0.4.9 all of these but the 16K chunks and the 8-bit path for prompts under 4,096 tokens are the server's
  defaults.
- **Against 0.4.2** (the same settings with 4 slots and without the
  faster hyper-connection kernels: 7,688 / 8,020 / 8,047 / 7,867 / 7,783 / 7,247 / 6,618 / 6,242 / 5,875 / 5,093,
  mean 7,048; the 1M prompt in 192.9 s): 2.6 to 9.8 % faster, 5.8 % in the mean. The new kernels alone are worth 2.5
  to 4.6 % (8K to 128K prompts, both forms in one session in the order off, on, on, off); the rest is the difference
  between two sessions.

## Nibbler 0.4.2 and 0.4.11: several requests at once

The C# new-code request sent 1, 2, 4 and 8 times at the same moment, as an agent with helpers sends them. The user's
runs of the Nibbler App's benchmark: server 0.4.2 with the prefill settings of 0.4.3 above without the faster
hyper-connection kernels (they change reading only), and server 0.4.11 with the settings of its prefill runs, the
higher of its two runs at each count (all from run 2, the release package's). The chart shows the higher of 0.4.2
and 0.4.11 at each count; the column on the right has both.

```
Nibbler, the same request sent N times at once, the higher of two runs    (█ = 20 tok/s)
                                                    0.4.2 / 0.4.11
  1 at once  █████████████ 262                      262 / 253
  2 at once  ███████████████████████ 458            419 / 458
  4 at once  █████████████████████████ 501          466 / 501
  8 at once  ███████████████████████████████ 620    572 / 620
```

- **All requests together:** 262 with 1 (0.4.2), 458 with 2, 501 with 4, 620 with 8 (0.4.11; peak 701 in run 1,
  0.4.2: 662). Each of 2 writes 232.3 tok/s, each of 4 129.7, each of 8 83.1 (0.4.11's run 2; run 1: 79.6 with 8;
  0.4.2: 75.6); one request alone about 264 (0.4.2).

## Nibbler 0.4.2: prose

Writing text that is not code, one request at a time, thinking off, with [`tools/prosebench.py`](tools/prosebench.py).
Server 0.4.2 with the same settings as its requests at once, two runs.

```
Nibbler 0.4.2, the 6 prose tests, run 2 (the better of 2 runs)    (█ = 10 tok/s)
                                                              run 1 / 2   tokens          drafts taken
  Short story          ██████████████ 137                     140 / 137   1,189 / 1,175   47 / 37 %
  Essay                ██████████████ 143                     135 / 143   1,041 / 928     43 / 43 %
  Explain a fridge     ███████████████ 145                    147 / 145   738 / 741       38 / 40 %
  Letter               █████████████████ 169                  150 / 169   507 / 474       41 / 44 %
  Rewrite, present     ██████████████████████████████████ 338 331 / 338   312 / 312       73 / 76 %
  Translate to German  █████████████ 126                      129 / 126   387 / 392       34 / 35 %
  Mean of the 6        ██████████████████ 176                 172 / 176
```

- **Mean of the 6 speeds: 176 in run 2,** 172 in run 1. All tokens over their writing time: 146.2 and 149.1 in the
  two runs. Speeds from the server's own timings. No answer reached its limit (800 tokens for the letter, 1,000 for
  the explanation, 1,200 for the others); the longest, the story, took 8.6 s.
- **Free prose runs at 126-169 tok/s** in run 2 (129-150 in run 1), slower than new code (224-264): the DFlash 2
  drafter guesses fewer of the next words in prose (34-47 % of its drafts taken). The rewrite copies most of the
  passage, so most drafts are taken (73-76 %) and it runs at 331-338 tok/s.
- **The answers differ from run to run** (sampled at temperature 1), so their lengths do too. Three earlier runs
  with the same server were within 6 % of the two runs' means on every test but one, where the rewrite ran on to its
  limit (1,200 tokens, 270 tok/s).
- **Server 0.4.11,** with the settings of its prefill runs, three runs: mean of the 6 speeds 171.3 and 174.4 with
  `tools/prosebench.py`, and 179.4 with the same tests in `tools/appbench.py` (the release package's run). The 174.4
  run: story 132.4, essay 142.5, explanation 142.1, letter 154.4, rewrite 341.0, translation 134.0. The 179.4 run:
  story 134.7 (it reached its limit, 1,200 tokens), essay 146.4, explanation 149.2, letter 158.4, rewrite 349.4,
  translation 138.4.

In the charts below, Nibbler's prose number for each test is its best single run: the story from 0.4.2's run 1, the
letter from its run 2, essay, explanation, rewrite and translation from the 0.4.11 run of 179.4. The mean of the 6 is
one run's own: 179 (0.4.11's 179.4; its other runs 174.4 and 171.3; 0.4.2: 176 and 172).

## Against Basalt 0.8.0 and llama.cpp b13358

"Nibbler RTX Spark" is Nibbler on the Surface Laptop Ultra under Windows, the machine of every number here. "Nibbler DGX Spark" is the Linux version on a DGX Spark design, an ASUS Ascent GX10 (GB10, 128 GB): server 0.4.8 built with `build.sh`, DGX OS 7.6.0, driver 580.178.04 / CUDA 13.0, NVIDIA's checkpoint, server defaults with 1M context and 8 slots, the same `tools/appbench.py` tests, one run of each, from three sessions (more machines welcome: [test page](docs/linux-spark-tests.md)). Only the RTX Spark's numbers are the runs described above, each figure the higher of its runs; the DGX Spark ran 0.4.8's defaults, without the speed options.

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
  Nibbler RTX Spark  ██████████████████████████████████████████ 423
  Nibbler DGX Spark  █████████████████████████████████ 330

Write new code                            (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          ██████ 57 / 58 / 58
  Basalt             ███████████████▒▒ 149 / 151 / 166
  Nibbler RTX Spark  ████████████████████████▒▒ 238 / 257 / 254
  Nibbler DGX Spark  ████████████████████▒▒▒ 198 / 228 / 215

Rewrite a whole file                      (█ = 20 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          ████ 81 / 74 / 77
  Basalt             ███████████████▒▒▒ 358 / 291 / 304
  Nibbler RTX Spark  ██████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 1,305 / 596 / 633
  Nibbler DGX Spark  ██████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 754 / 440 / 494

Edit a file as an agent does              (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          ████████ 81 / 78 / 77
  Basalt             ████████████████████████████▒▒▒ 314 / 284 / 287
  Nibbler RTX Spark  ████████████████████████████████████████████████████████▒▒▒ 575 / 562 / 589
  Nibbler DGX Spark  ██████████████████████████████████████████████▒▒▒▒ 499 / 457 / 481

Write tests                               (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          █████▒▒ 51 / 66 / 61
  Basalt             ████████████████▒▒▒▒▒ 161 / 206 / 204
  Nibbler RTX Spark  ██████████████████████████▒▒▒▒ 257 / 301 / 289
  Nibbler DGX Spark  ████████████████████▒▒▒▒▒▒ 202 / 260 / 260

Think, then code                          (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          █████ 51 / 50 / 46
  Basalt             ██████████▒▒ 119 / 99 / 110
  Nibbler RTX Spark  ██████████████████▒▒ 205 / 181 / 188
  Nibbler DGX Spark  ███████████████▒ 163 / 155 / 148
```

All tokens over their writing time: Nibbler 265, Basalt 152, llama.cpp 57.

### Prose

Writing text that is not code, with [`tools/prosebench.py`](tools/prosebench.py). Basalt, llama.cpp and Nibbler 0.4.2
in one session with the settings above (Nibbler with the settings of its prose run), two runs each. Basalt's and
llama.cpp's numbers are the mean of their two runs. Nibbler's number for each test is its best single run, of 0.4.2's
two and 0.4.11's three (essay, explanation, rewrite and translation from its run of 179.4); its mean of the 6 is the
best run's own (179.4, 0.4.11; 0.4.2: 176 and 172).

```
Prose, mean of the 6 tests                (█ = 5 tok/s)
  llama.cpp          ██████████ 48
  Basalt             █████████████████████ 103
  Nibbler RTX Spark  ████████████████████████████████████ 179
  Nibbler DGX Spark  ██████████████████████████████ 152

Prose, each test                          (█ = 5 tok/s)
  Short story, ~800 words
    llama.cpp          ████████ 40
    Basalt             █████████████████ 83
    Nibbler RTX Spark  ████████████████████████████ 140
    Nibbler DGX Spark  ███████████████████████ 114
  Essay, ~800 words
    llama.cpp          █████████ 43
    Basalt             █████████████████ 86
    Nibbler RTX Spark  █████████████████████████████ 146
    Nibbler DGX Spark  ███████████████████████ 117
  Explain a fridge to a 14-year-old
    llama.cpp          ████████ 42
    Basalt             ██████████████████ 91
    Nibbler RTX Spark  ██████████████████████████████ 149
    Nibbler DGX Spark  ███████████████████████████ 133
  Letter to a landlord
    llama.cpp          ██████████ 48
    Basalt             ██████████████████ 91
    Nibbler RTX Spark  ██████████████████████████████████ 169
    Nibbler DGX Spark  ███████████████████████████ 135
  Rewrite a passage in the present tense
    llama.cpp          ███████████████ 76
    Basalt             ██████████████████████████████████████ 189
    Nibbler RTX Spark  ██████████████████████████████████████████████████████████████████████ 349
    Nibbler DGX Spark  █████████████████████████████████████████████████████████████ 304
  Translate a passage into German
    llama.cpp          ████████ 41
    Basalt             ███████████████ 77
    Nibbler RTX Spark  ████████████████████████████ 138
    Nibbler DGX Spark  █████████████████████ 106
```

- **All tokens over their writing time:** Nibbler 149 (its better run), Basalt 89, llama.cpp 44.
- **Prose is slower than code for every engine:** the drafter guesses fewer of the next words. Nibbler's drafts were
  taken 34-43 % of the time on free prose (74 % on the rewrite), Basalt's 40-54 % (73 %), llama.cpp's 16-24 % (54 %).
  Nibbler is still 1.6 to 1.9 times as fast as Basalt in every test and 3.4 to 4.6 times as fast as llama.cpp.
- **Run to run:** the two runs of a test differed by up to 13 % (Nibbler's letter, 150 and 169), except Basalt's
  rewrite, 226 and 152. The answers differ from run to run (sampled at temperature 1), and so does their length.

### Prefill (reading the prompt)

Nibbler's numbers are the higher of its runs above at each length, all of 0.4.11 (64K from its run 1, the rest from
run 2).

```
Prefill: reading a prompt of source code  (█ = 200 tok/s)
  4K
    llama.cpp          ████████████ 2,444
    Basalt             ██████████████████████████████████████ 7,571
    Nibbler RTX Spark  ██████████████████████████████████████████ 8,490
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
    Nibbler RTX Spark  █████████████████████████████████████████████ 9,090
    Nibbler DGX Spark  ████████████████████████████████ 6,473
  64K
    llama.cpp          ████████████ 2,498
    Basalt             ███████████████████████████████████████ 7,764
    Nibbler RTX Spark  ████████████████████████████████████████████ 8,858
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
    Nibbler RTX Spark  ████████████████████████████████████ 7,283
    Nibbler DGX Spark  ████████████████████████████ 5,644
  1M
    llama.cpp          out of GPU memory
    Basalt             ████████████████████ 4,051
    Nibbler RTX Spark  ███████████████████████████████ 6,214
    Nibbler DGX Spark  █████████████████████████ 4,946
```

### Requests at once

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
an agent's helper sees. Nibbler RTX Spark's 2, 4 and 8 at once are 0.4.11's run 2, which measured both.

## In short

- **Writing:** Nibbler is faster than both in every test, 1.4 to 3.6 times as fast as Basalt and 3.6 to 16 times as
  fast as llama.cpp.
- **Prose:** Nibbler 179 tok/s on average over the 6 tests, Basalt 103, llama.cpp 48: 1.6 to 1.9 times Basalt's speed
  and 3.4 to 4.6 times llama.cpp's in every test.
- **Prefill:** Nibbler reads faster than Basalt at all ten lengths: by 8 to 14 % at 4K, 8K and 64K, by 21 to 26 % at
  16K, 32K and from 128K to 256K, by 33 % at 512K and by 53 % at 1M (6,214 against 4,051 tokens a second). They were
  measured in different sessions, and a few percent is what a session changes. Both read about three times as fast
  as llama.cpp or more; llama.cpp cannot hold a 1M-token prompt here.
- **Requests at once:** Nibbler writes the most at every count, 620 tok/s with 8 against Basalt's 481 and llama.cpp's
  134.
