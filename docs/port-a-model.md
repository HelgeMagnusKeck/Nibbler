# Bringing a model to this server

For somebody who wants to run a model of their choice at the full speed of their computer, alone or with a coding agent.
This page is the way from a published model to a finished kernel: when it is realistic, what can be taken from the
kernels that are here, and the order of the work, each step with its proof. How a kernel is made up is in
[write-a-kernel.md](write-a-kernel.md), what server and kernel promise each other in
[kernel-interface.md](kernel-interface.md).

## When it is realistic

- **Speed on a known GPU is what you want.** A kernel is written for one model on the GPUs it names. To just run a model
  somewhere, a general engine is less work.
- **Something runs the model correctly today:** the publisher's PyTorch code, vLLM, llama.cpp. This is the *reference
  implementation*. Without one nothing can be proven. Do not start.
- **The weights fit,** with the state of the conversations and the work buffers ([below](#before-you-start)). If the
  experts do not fit into the GPU's memory they must live beside it, which is a second project. `kernels/cascade3` does
  it in its x64 build.
- **The model is near enough to one that is here.** From easy to hard: another size of the same architecture; known
  layers in another order, with another chat format; one new kind of layer; several at once. A new kind of layer means
  new CUDA code, a new state per conversation and new rules for the cache.
- **The GPU is one a kernel here is made for:** compute capability 12.1 (N1X, GB10) or, for `cascade3`, 8.9. Another one
  is [a task of its own](#another-gpu). Do one of the two first.

A first version that answers correctly has 6,000 to 10,000 lines of engine and about 3,000 of tests. The three kernels
here have 27,000 to 50,000 lines without their tests. Most of the difference is speed.

## Before you start

**The files:** the weights, the configuration, the tokenizer, the chat template and the reference implementation, with
checksums compared. Code from a model's folder is a stranger's program: read it before you run it, and look at its
license. It is read and described here, not copied. Make a list of all tensors with type and shape from the headers of
the files, as in `kernels/qwen4/docs/spec`. Every tensor belongs to a part you can name.

**The memory.** Add up, in the formats you will serve (worked examples: `docs/memory.md` of each kernel):

| Part | How much |
| --- | --- |
| weights | values x bytes per value: BF16 2, 8-bit formats 1, NVFP4 0.56 |
| conversations | bytes per token of keys and values, x context x slots |
| state of recurrent layers | fixed per slot, and the same again for each snapshot |
| work buffers | 0.6 to 2.7 GiB in the kernels here, most of it for a chunk of a prompt |

**The speed limit.** While a reply is written the GPU mostly reads memory. The bytes of all weights one token touches,
divided into the memory's bandwidth, are the most tokens per second one row at a time can reach. An N1X reads about 270
GB/s. Qwen4 as it is published needs 4.84 GiB per token, so about 50 tokens per second. Smaller formats and drafts raise
that; no cleverness in the kernels does. If the limit is too low even in 4 bits, choose another model.

**What you want from it:** the length of a conversation, requests at once, tools, pictures. All but the plain chat can
come later: what `Abilities` does not promise, the server does itself or refuses.

## What the finished kernels give you

`python tools/get_kernels.py all` fetches them into `kernels/`. A kernel includes nothing from another one. So what you
take you **copy** into your own folder, with its test, and rename the targets to begin with your kernel's name. The
license is MIT. Helpers every kernel needs are in `sdk/` already.

**General enough to copy,** with paths below `kernels/`:

| What | From | To know |
| --- | --- | --- |
| matrix products for BF16, NVFP4 and 8-bit integer weights | `nano5/kern/prod` | needs nothing outside its folder. Outputs a multiple of 16; inputs of 64 (BF16) or 256 (NVFP4, 8 bits). 1 to 32 rows for writing, any number for prompts, with the same bits per row; prompts also with inputs in 8 bits or as two 4-bit terms. Compute capability 12.1. The most valuable part |
| the same with other forms: rounds of 33 to 64 rows, codes in 2 bits, block scales in 5 | `qwen4/kern/prod` | needs `qwen4/gpu` too |
| products of a prompt's rows with 4-bit weights, dense and by expert | `cascade3/nh/gemm` | `gemm.cu` runs on 8.9 as well, `gemm_n4.cu` needs 12.1. Its layout R8 also suits the processor's cores. Needs `nh.h`, `machine.h`, `pdl.cuh` |
| BF16 to NVFP4 while loading | `cascade3/nh/quant.cpp` | to R8; for the layout of `kern/prod` see `prod_nvfp4_layout` and `load/fragment.h` |
| which tensor is where in the files | `cascade3/model` | reads headers only |
| fast reads past the file cache | `qwen4/load/reader.h`, `reader.cpp`, `reader_linux.cpp` | as fast as the SSD. Which tensor goes where is the model's own: `qwen4/load/plan.cpp`, `nano5/nano/weights.cpp` |
| the choice of a token | `cascade3/nh/sample`, or `nano5/nano/sample.*` with `sample_dev.*` | the first works on the GPU, sees the 256 most likely of up to 131,072 ids and needs `pdl.cuh`; the second sees the whole vocabulary and draws on the processor |
| conversations that share memory through the GPU's page tables | `nano5/nano/kv_pool.*` | made for rows that lie by layer, slot and position |
| copies from the text as drafts | `nano5/nano/copy_index.h` | the index only, no GPU |
| `names.h`, the log, Python's rules for white space | `qwen4/names.h`, `qwen4/engine/log.*`, `qwen4/chat/pytext.h` | code taken from a kernel expects `names.h` |

The programs of `tests/text`, `tests/chat` and, in `qwen4` and `nano5`, `tests/load` and `tests/kern/prod` are frames to
fill with your own expected values. `tests/run.py` starts a kernel's tests.

**Made for one model.** Read these as examples: they have the sizes of their model written into them, and they are fast
because of it.

- `qwen4/kern` without `prod`: gated linear attention (`gdn`), attention over selected groups (`qsa`), hyper-connections
  (`hc`), an n-gram table (`ple`), experts, output head, drafter. `nano5/kern` without `prod`, and `nano5/nano`:
  recurrent layers (`gdp`), sparse attention (`dsa`), experts with a sparse activation, the model's own draft layer.
  `cascade3/nh`: Mamba-2, attention (`fattn`), experts on GPU and cores, a drafter (`dflash`).
- `text/` and `chat/`: how a text is cut, the special tokens, the chat format, the reader of replies. The structure can
  be kept. `vision/` and `media/` in `qwen4` and `nano5`: their image encoders.
- `qwen4/engine`, `nano5/nano/engine.cpp`, `cascade3/nh/engine`: rounds, slots, cache. Choose the one whose state is
  like yours.

**Which one to begin from.** Copy `kernels/fake` for the frame and take parts from the others. Only for another size of
the same architecture copy a whole kernel; then its constants are your list of work.

## The steps

A step is done when its proof has run, not when its code is written. A proof is a program that prints what it compared
and ends with 0 or 1. Only one program at a time may use the GPU.

**1. Write the model down.** One section per kind of layer: every operation in order, with shapes, types, epsilons, the
tensors it uses, and the place in the reference that shows it. And the state a sequence leaves behind: it decides how
the cache works. The `docs/model.md` of each kernel shows the form.
*Proof:* every tensor is used exactly once. A second implementation was compared, and where the two differ an experiment
decides. What is open stands on a list.

**2. Build your own reference.** A slow program that follows the description, in Python and numpy, or the publisher's
code with hooks. Those of the kernels (`tests/reference`) have 600 to 1,100 lines. It writes the *stored values*: token
ids; the embedding; the stream after every layer; input and output of one layer of each kind; the chosen experts; the
logits at every position; some 30 tokens written greedily. Take a short chat, some plain text, and a text longer than
every threshold of the model.
*Proof:* number formats decode as they are defined. Token by token gives what all at once gives. The greedy tokens are
those of another engine with the same weights.

**3. Descriptor and front.** Tokenizer, chat format, reader of replies. No weights and no GPU: until there is an engine,
keep the example's and let it write a fixed reply. Expected ids come from the publisher's own library and template,
never from your code. Include what is odd: many scripts, emoji, long runs of spaces, broken UTF-8, the text of special
tokens typed by a user, tool calls and their results, several turns, thinking kept and left out.
*Proof:* hundreds of conversations give the reference's ids, token for token (`cascade3_kernel_tests` compares 668
requests). A chat over HTTP answers. A folder with another model is refused with a sentence that helps.

**4. Load the weights.** `plan` first: it adds up what the start needs, from headers alone. Then reading, and changing
the layout on the way. Every weight is in memory once.
*Proof:* what was allocated is what `--plan` said. For some matrices of each kind, a product on the GPU equals the same
product computed from the file on the processor.

**5. The numbers: one CUDA kernel at a time.** Each against plain arithmetic in double precision, on the model's
matrices and on made-up values: one row, many rows, a last block that is not full, an empty range, the largest values
that occur. A kernel test needs no whole model and is the fastest place to find a mistake.
*Proof:* the error is no larger than the rounding of the format explains, and a row has the same bits whatever rows are
computed beside it.

**6. Layer against reference.** The simplest path that can be right: one sequence, nothing joined, no graph, no drafts,
weights as published where they fit. Compare the stream after every layer. Also feed single layers with the reference's
input: that names the wrong layer at once, and a slice of the model loads quickly. `nano5_golden --blocks a:b` does
this. If a weight is already in a smaller format, give the reference the same format, or you cannot tell a mistake from
rounding.
*Proof:* the relative error is small and grows smoothly from layer to layer. The experts are the same but for near ties.

**7. The first token, then slow and right writing.** Read the prompt whole and take the most likely token. Then write
one token at a time. Keep this path for good: every faster one is compared with it. In `cascade3` it is `nh/kernels.cu`,
which the test `step` holds against the fast form.
*Proof:* at every position where the choice is clear the most likely token is the reference's, and the greedy tokens
agree at least up to the first near tie. On this path a prompt read whole and the same tokens fed one by one leave the
same state.

**8. Behind the server.** `submit`, `cancel`, `status`, sampling in the order the interface names, stop tokens, the end
of the context, `Need`.
*Proof:* the model's default sampling works, not only temperature 0. A tool call goes out and its result comes back. A
cancelled request frees its slot. A start that does not fit says what would.

**9. The quality of the formats.** Weights in fewer bits are the largest gain in speed and the largest loss of quality,
so measure before you build on them. Two distances count, as the mean KL divergence over some thousand positions of
prose and code. The engine against the reference *in the same formats* is your code, and must be near zero: 0.00001 to
0.0013 in `cascade3`. These formats against the published weights are a decision: 4 bits for all dense layers cost
`cascade3` 0.18, 8 bits would cost 0.02. Judge one kind of matrix at a time; calibrated 4-bit values lose much less than
rounded ones. The `docs/numbers.md` of the kernels have measured tables. `nano5_kl`, `qwen4_gate_run` and
`cascade3/tests/reference/cascade_quant.py` show how to measure.
*Proof:* both numbers are written down, and the second one is accepted.

**10. Cache and snapshots.** Keys and values can be cut at any token. A recurrent state cannot: it goes on only where a
copy of it was made. So the places where clients come back need snapshots: the end of the system prompt, shortly before
the end of a prompt, where two prompts part. `docs/cache.md` of each kernel tells where and why.
*Proof:* the next turn from the cache gives the tokens, and with one form of reading the bits, of a read from the start.
A request with another `cache_salt` finds nothing.

**11. Several requests at once.** Rows of several slots in one round share the read of the weights: a second request
costs much less than a first one. A prompt is read in parts, so that replies do not stand still.
*Proof:* requests that run together write what each writes alone, near ties apart if your widest rounds give up equal
bits. Nobody waits for ever. Cancelling one leaves the others alone.

**12. Speed.** [The next section](#speed-without-losing-correctness).
*Proof:* after every change the same tokens and, within one form, the same bits; and two measurements.

**13. Unload and load.** A server does it all day. [write-a-kernel.md](write-a-kernel.md#4-the-engine) says what to look
for.
*Proof:* a `reopen` test: three loads in one process with the same tokens and no memory left behind. Then
`tests/server/switching.py` with other models in between.

**14. Beside other models.** Take turns on the GPU and promise `turns` ([the rules](kernel-interface.md#the-gpu)). Work
that no request waits for counts too: an image encoder, a thread that keeps the clocks up.
*Proof:* `tests/server/together.py`: the same texts alone and beside another model. If a waiting model makes you read in
shorter parts, your parts must give the same bits, or the texts may differ at near ties; then say so in your documents.

**15. The files for others.** `README.md`, `AGENTS.md`, `LICENSE`, `model.json`, `NOTICES.md` if there is code by
others, and documents: the model, the formats, the options, the memory, measured speeds with the settings they were
measured with.
*Proof:* `python tests/text_rules.py <your repository>`, and `python tools/package.py --kernel` makes an archive the
server accepts ([kernels.md](kernels.md)). A build on the second system passes the same tests.

## Speed without losing correctness

**Same bits first.** The order of a floating point sum decides its last bits. If every matrix has one fixed order,
whatever the number of rows, a fast form can be compared with the slow one for equality. Then a missing row or a wrong
wait shows at once, and no tolerance has to be argued about. The build sets `--fmad=false`, so that the compiler joins
no operations by itself. The rules are in [`qwen4/docs/numbers.md`](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Qwen4-35B-A3B/blob/main/docs/numbers.md).

**What changes numbers** (another format, approximate functions, another order) is measured as in step 9 and is an
option that says `changes_output`, or it is part of the kernel's standard with its distance written down.

**In what order to look.** Measure where a round's time goes, then take these in turn.

1. *Fewer bytes per token.* Formats, zeros that need not be read, a coarse first look at the output matrix.
2. *No gaps.* A launch costs about 18 us, inside a CUDA graph under 1 us. Then kernels that overlap, then small ones
   joined.
3. *More tokens per read.* Copies from the text, a draft layer or a drafter, several requests in a round. A wrong draft
   must leave no trace in a recurrent state.
4. *Prompts.* Thousands of rows are limited by arithmetic, not by memory. They want tensor cores and short inputs.

**How to compare two versions:**

- In turns, old, new, new, old (A B B A), within one session, with the same requests and pauses of the same length.
- A warm computer is slower. Long reads one after the other lost 7 to 23 % on an N1X, and two sessions differ by up to
  10 %. A comparison with yesterday's number says nothing.
- A variable that switches one form off makes both versions out of one build.
- What gains less than the noise is not kept: it costs readers and tests for good.

## Another GPU

`runs_on` refuses every GPU a kernel is not made for, and so should yours. Another architecture may give other last
bits: judge that as in step 9. Within one build the bits must still agree.

**The same instructions, another size** (compute capability 12.0 has the 4-bit tensor instructions too):

1. Build for the architecture (`CMAKE_CUDA_ARCHITECTURES`), let `runs_on` accept it, and take out the lines that leave a
   kernel out of an x64 build.
2. Set the number of SMs: in `qwen4` `gpu/chip.h` (`-DQWEN4_SMS=<n>`), in `cascade3` `nh/machine.h`, in `nano5` a
   constant `kSMs` in several files. Never more than the GPU has: some kernels need their whole grid at once and would
   wait for ever.
3. Run the tests of single kernels. The number of SMs may decide who computes what, never the result. Where a sum
   depends on the grid, the grid is a constant of its own (`kCtas` in `qwen4/kern/hc/hc.h`): leave it at first.
4. Then tune what was cut for the old chip: tiles, chains per matrix, rows per part of a chunk.

**Memory of its own.** N1X and GB10 share one memory between GPU and processor, so tables in pinned memory are read
nearly as fast as the GPU's own. A card reads them over PCIe, at 13 GB/s in the laptop `cascade3` was tuned on. Move
what a round reads much of.

**An older GPU** has no 4-bit tensor instructions: NVFP4 weights are widened and multiplied in 16 bits. The x64 build of
`cascade3` does that, with one source for both machines and what differs in `nh/machine.h`.

## How to judge a difference

A choice is *clear* when the best token leads the second by 1.0 or more in the logits. Elsewhere two correct programs
may differ.

| What you see | What it mostly is |
| --- | --- |
| the error jumps at one layer | a mistake in that layer |
| the error grows smoothly | rounding, or the format |
| another token where the choice is clear | a mistake, until you can show it is none |
| two runs of one program differ | a race, or work divided by measured time |
| right alone, wrong beside others | rows or states of two requests mixed up |
| right when short, wrong when long | a threshold, the border of a chunk, an empty range |
| wrong only in the first requests | weights or tables still being copied |
| wrong only after a second load | a static variable from the first one |

Look for the first place that differs, not for the largest difference. If a bound fails, find the reason; a bound is
changed only when a measurement shows that rounding alone exceeds it.

## Mistakes that cost time

- **Fluent is not right.** With a wrong epsilon, a norm applied as `w` instead of `1 + w`, or a branch that reads the
  stream after the mixer instead of before it, the text still reads well. Only numbers show it.
- **The order inside a byte.** Which of two 4-bit values comes first is decided by the loss on real text, not by
  statistics of the weights.
- **Block scales in FP16** can become zero. Use BF16 or FP32.
- **Start and stop tokens** are what the configuration says, not what is usual. There can be several stop tokens.
- **A kernel that starts early** (programmatic dependent launch) may read its weights before the kernel in front has
  finished writing them. One system can hide this and the other show it.
- **The model's own reply comes back** in the next turn, cut into other tokens where text meets text the client added.
  Encode the parts apart, or the cache misses.

## With a coding agent

- One step at a time, with its proof as the goal. "Bring model X to this server" as one task fails.
- Files carry the knowledge, not the conversation: the description, the list of open questions, and a page with each
  step's proof, its command and its result. A new session begins with them.
- One session writes the reference and another the engine, from the same description. Otherwise one misreading is in
  both, and the test passes.
- Ask for the printed numbers, not for "it works". The agent changes no bound, leaves out no case and edits no stored
  value to pass a test. It stops and says what it knows.
