# Porting Nibbler to another model

For developers who want to run a different model on this code base. It says when that is realistic, what can be reused,
the order of the work, and how each step is proven before the next one starts. A coding agent can be led through the
same steps with [skills/port-model/SKILL.md](skills/port-model/SKILL.md).

The steps come from our own two ports. Nobody else has followed this guide yet: if a step is unclear or wrong, please
open an issue.

Nibbler has been ported twice, and both ports are public. Read them beside this guide:

| Fork | Model | Use it as the example for |
| --- | --- | --- |
| [Nibbler-Nemotron-Labs-Cascade-3-30B-A3B](https://github.com/HelgeMagnusKeck/Nibbler-Nemotron-Labs-Cascade-3-30B-A3B) | Mamba-2, attention, MoE | a reference model with its description (`tools/ref`), an engine with a README (`src/nh`), an x64 PC with a small GPU |
| [Nibbler-Mistral-5-Nano](https://github.com/HelgeMagnusKeck/Nibbler-Mistral-5-Nano) | linear and sparse attention, MoE | a port that keeps `src/kern/prod` and the file reader, a layer-by-layer test (`tests/nano/golden.cpp`), another chat format |

Comments in the code cite `docs/spec`, `docs/design` and "lever" numbers. Those are working notes that are not
published. Read past them: what you need is in the comment itself or in the component's README.

## When a port is realistic

- **You want speed on one known machine.** Nibbler has no portability layer: kernels, memory plan and number formats
  are written for one model on one chip. To just run a model, llama.cpp or vLLM is the right tool.
- **There is code that runs the model correctly today** (the official PyTorch code, vLLM, llama.cpp). Without it nothing
  can be verified. Do not start.
- **The weights fit.** Add up the tensors in the format you will serve, the KV cache or recurrent state for your
  context, and working buffers. If they do not fit, experts must live in system memory, which is a second project.
- **The model is close enough.** From easy to hard: the same architecture in another size; a known architecture with
  another chat format; a new kind of layer (new kernels, new state, new cache rules); several new kinds at once.
- **The GPU is the same.** `src/gpu` refuses anything but compute capability 12.1, and `src/kern` uses that chip's 4-bit
  tensor-core instructions. Another GPU is a port of its own (the Cascade fork has one: x64, compute capability 8.9).
  Do one first, then the other. See
  [Another GPU](#another-gpu).

Size of the two ports in C++ and CUDA: the first version that answered requests had 6,000 and 10,000 lines of engine and
about 3,000 lines of tests. Today both engines have about 22,000 lines. Most of the difference is speed.

A port is a fork: this repository runs one model on one chip ([CONTRIBUTING.md](CONTRIBUTING.md)).

## What can be reused

| Folder | For a new model |
| --- | --- |
| `src/net`, `src/json` | Keep. |
| `src/server` | Keep. It talks to the engine only through `engine_api.h`. Change the token ids (`generate.cpp`, `server.cpp`, `structured.cpp`, `fake_engine.cpp`), the sampling defaults, the text that ends an over-long thinking, the options in `main.cpp`. |
| `src/text` | Keep the merge loop, the hash table and the UTF-8 stream. New: the reader of the tokenizer file, the pre-split scanner, the character-class table. |
| `src/chat` | Keep the structure (segments, caches). New: how a request is rendered, how a reply is parsed. |
| `src/grammar` | JSON output and strict tools. The compilers are general; the vocabulary, the marker ids and the tool-call form are not. Leave it for later and refuse such requests until then. |
| `src/gpu` | Keep on the same chip: start-up, memory arena, streams, graphs. |
| `src/model`, `src/load` | Keep the safetensors index and the file reader. New: the config, which tensor goes where and in what layout. |
| `src/kern/prod` | Matrix products in BF16, NVFP4 and 8 bits. Keep: this is the most valuable part for a new model. |
| other `src/kern/*` | Only if your model has exactly that layer: `gdn` gated delta net, `qsa` sparse attention, `moe` softmax router with gated experts, `hc` hyper-connections, `ple` n-gram embedding, `head` output head, `draft` this model's drafter. |
| `src/engine`, `src/vision` | This model's forward pass, caches, drafts and image encoder. Read them as an example, write your own. |
| `tests/json`, `tests/net`, `tests/server`, `tests/chat`, `tests/text` | Keep the programs, replace the expected values. |

Put the new engine in a folder of its own (`src/<model>`), list it in `components.cmake`, and link the server with it
instead of `src/engine` (`src/server/CMakeLists.txt`). Both ports did this.

## Another GPU

The kernels are written for compute capability 12.1. On a GPU that has the same 4-bit tensor-core instructions (compute
capability 12.0) the order is:

1. Compile for the new architecture and relax the check in `src/gpu/device.cpp` (`start()`).
2. Set the SM count: `kSMs` in `src/gpu/chip.h`, or `-DNIBBLER_SMS=<n>` in the environment variables `CXXFLAGS` and
   `CUDAFLAGS` before the first configure. It must not be larger than the GPU's: one prompt kernel could hang.
3. Run the kernel tests. They compare the paths of one build with each other and with the CPU, so they must still pass:
   the grids sized by `kSMs` never change a result.
4. Then tune what is still cut for 48 SMs or a 24 MiB L2. The tables in [src/gpu/README.md](src/gpu/README.md) ("SM
   count") list every such place and why it stayed: mainly the hyper-connection reads of the writing path, the number
   of chains per matrix (`prod_chains`, `prod8_chains`) and the rows per sub-chunk of the hyper-connection chunk read.

A change in step 4 that splits a sum in another way gives other last bits, and so may another architecture's `mma`
instruction. That is not an error: judge it by the KL divergence and the top-1 agreement with the reference (step 8
below) and the bounds of `forward_tests`, not by bit identity. Between paths of the same build (one row or many, one
request or several) the bits must still agree.

We have only 48-SM chips. There, a build for 36 SMs gives the same bits as one for 48, and a build for 170 compiles and
passes the kernel tests that can run on fewer SMs. No speed above 48 SMs has been measured by us.

## The steps

Do not start a step before the check of the one before it passes. Every check is a program that prints what it compared
and exits 0 or 1. GPU programs run one at a time, through `tools/gpu.ps1` or `tools/gpu.sh`.

**1. Collect.** Checkpoint, config, tokenizer files, chat template, the official model code. Compare the files' checksums
with the publisher's. `tools/list_tensors.py` lists every tensor from the file headers.
*Check:* every tensor belongs to a part you can name. The memory sum fits. Bytes read per written token, divided into the
memory bandwidth, give a speed limit you can live with.

**2. Write the model down.** One page per kind of layer: each operation in order, with shapes, data types, epsilons,
which tensor it uses, and the line of the official code that shows it. Include the state each sequence keeps. Compare with
a second implementation and note every place where the two differ.
*Check:* every tensor is used exactly once. Every open question is on a list, with the experiment that decides it.

**3. Build a reference.** A slow, simple CPU program that follows your description, or the official code itself with
hooks. Let it write golden files: token ids; the embedding; the hidden state after every layer; input and output of one
layer of each kind at every position; each kind of state; the chosen experts and their weights; the top 20 logits at
every position; all logits of the last one; 32 tokens written greedily. Use two prompts, a chat of about 300 tokens and
64 tokens of plain text, and later one that is longer than every threshold in the model (sparse selection, windows).
It may be slow: the two ports' references are 700 and 1,200 lines of numpy and need 10 and 7 minutes on the CPU.
*Check:* number formats decode as their definition says. Token by token gives the same as all at once. The greedy
tokens are the same as those of another engine with the same weights. The text makes sense.

**4. Tokenizer and chat format.** No model weights needed. Make the expected ids with the publisher's own tokenizer
library and chat template, never with your own code. Include odd input: other scripts, emoji, long runs of spaces, invalid
UTF-8, special-token text typed by a user, tool calls, tool results, several turns, thinking kept and dropped.
*Check:* `text_tests` and `chat_tests` reproduce every id. `server_tests` pass with the fake engine
(`nibbler --fake`): the whole HTTP side works before there is a model behind it.

**5. Loader.** *Check:* the loaded bytes add up to the plan. For a few matrices of each kind, a product with the loaded
matrix equals the same product computed on the CPU from the file.

**6. Kernels, one at a time.** Each against a CPU version in double precision, on real weights and on made-up numbers.
Test one row, many rows, an uneven last block, an empty range, the largest values that occur.
*Check:* the error is no larger than the rounding of the format explains.

**7. The plain forward pass.** The simplest correct path: one sequence, no drafts, no fused kernels, no graphs, weights as
shipped where they fit. Compare layer by layer with the golden files. Also run single layers fed with the reference's
input: that finds the wrong layer at once, and a slice of the model fits beside other work.
If the engine already stores some weights in a smaller format, run the reference with those weights in that format too;
otherwise you cannot tell a mistake from the format.
*Check:* per layer, the relative error is small and grows smoothly. The chosen experts agree except on near ties. The
top token agrees at every position with a clear winner. The 32 greedy tokens agree, at least up to the first near tie.

**8. Quality of the number formats.** Measure two distances separately, as mean KL divergence over a few thousand
positions of prose and code: the engine against the reference *in the same formats* (is the code right?), and those
formats against the original weights (is the format good enough?). `tools/kld` does the second one with llama.cpp; it
needs a small program that writes your engine's log-probabilities, as `tests/gate/gate_run.cpp` does for this one.
*Check:* the first is close to zero. The second is a number you decide to accept, and write down.

**9. Behind the server.** Implement `fp4::Engine` from `src/server/engine_api.h`: submit, cancel, status, sampling, stop
ids, the context limit, the memory plan that `--plan` prints. Then the conversation cache, then several requests at once.
*Check:* the default sampling settings work, not only greedy. A tool call goes out and its result comes back. A cancelled
request frees its slot. A follow-up turn gives the same reply from the cache as from a cold read, and requests that run
together give the same tokens as each alone, both apart from near ties. A start that does not fit in memory says so.

**10. Speed.** Now fuse, reorder, use graphs, add drafts, shrink formats. One change at a time, and keep the plain path of
step 7 in the tests, because every faster path is compared with it.
*Check:* the same bits, or the reason why not and the KL divergence it costs. Greedy output with drafts equals greedy
output without. Speed is compared in alternating runs in one session (A B B A), since a GPU drifts by several percent.

## How to judge a difference

The top token is *decided* when it leads the second by 1.0 or more in the logits. Differences at undecided positions are
normal between two correct programs.

| What you see | What it usually is |
| --- | --- |
| one layer's error jumps, logits are off by 1 to 10 | a wiring mistake in that layer |
| the error starts small and grows smoothly over the layers | rounding or the number format |
| the top token differs only at undecided positions | rounding |
| the top token differs at decided positions | a mistake, until you can show it is not |
| two runs of the same program differ | a race, or work split by measured time |
| only the first requests after a start are wrong | weights or tables still being copied when they were first read |
| right alone, wrong together with others | rows or states of two requests mixed up |
| right when short, wrong when long | a threshold, a chunk border, an empty range (NaN) |

Values the existing tests use: this repository's `forward_tests` wants a relative error of at most 0.02 in the hidden
state and 0.2 in a logit with the expert choice fixed, and the expected token at 99.5 % of the decided steps. The Cascade
engine is 0.00001 (KL, at the one position checked) from its own reference in the same formats, while 4 bits for all
dense weights cost 0.18 against the original and 8 bits 0.02. The first number is the code, the others are the format.

When a bound fails, find the reason. A bound is only changed when a measurement shows that plain rounding already exceeds
it, and that measurement is written beside it.

## Mistakes that cost time

- **Fluent is not correct.** A norm applied as `w` instead of `1 + w`, a branch that reads the hidden state after the
  mixer instead of before it, a wrong epsilon: the text still reads well. Only the numbers show it.
- **The order of 4-bit values in a byte.** Statistics did not show which half comes first. The loss on real text did: 2.55
  against 10.29.
- **The official code's slow fallback can differ from what the model was trained with.** One repeated its groups in the
  wrong order. Compare with the fast kernels and a second implementation.
- **4-bit block scales in FP16.** Some are too small and become zero. Use BF16 or FP32.
- **Start and stop tokens.** Whether a start token is added is decided by the tokenizer config, not by habit. There can
  be several stop ids (`generation_config.json`).
- **A golden prompt that is too short** never runs the sparse attention or the second chunk.
- **Testing only greedy.** Clients send no temperature and get the default sampling, another path with other speed.
- **Copies on another stream.** A plain `cudaMemcpy` does not order itself with your own streams. Order the start-up
  copies and wait for the device once before the first request.
- **Overlapping kernels (programmatic dependent launch).** A kernel may load its "constant" weights before it waits for
  the one before it. If those weights were just computed, it reads old data. Windows can hide this and Linux shows it;
  running the pair inside a CUDA graph shows it on both.
- **The reply comes back spelled differently.** Text the server added is joined to the model's text in the next turn and
  gives other tokens, so the cache misses. Tokenize the two parts separately.
- **Models break the tool-call format.** Unknown names, bad quotes, two calls where one was asked. Decide what happens.
- **Quiet defaults.** One engine looked for a data file in the wrong folder, went on without it and wrote 20 % slower.
  A missing file is an error, or at least a line in the log.
- **Compilers differ.** GCC joins `a*b+c` into one rounding unless told not to, `char` is unsigned on Arm Linux, and the
  order of two calls in one expression is not fixed. The root `CMakeLists.txt` shows the flags.

## Working with a coding agent

- Give it one step at a time, with that step's check as the goal. "Port this to model X" fails.
- Start a new session for each step. The files of step 2 and 3 carry the knowledge, not the chat.
- Let one session write the reference and another the engine, from the same description. Otherwise one misreading ends up
  in both and the test passes. The comparison with a second engine in step 3 guards the description itself.
- Ask for the printed numbers, not for "it works". Read the comparison, not the code, first.
- The agent never changes a bound, skips a test or edits a golden file on its own.
- Reference code is read, not copied. Check its license.
