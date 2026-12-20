# Memory

What the Nibbler server keeps in memory, what every option costs, and which settings suit which machine.

Every number here was measured on one machine, the Surface Laptop Ultra (RTX Spark N1X, 128 GB, a 64 GiB GPU share),
with `nibbler.exe --plan` (server 0.4.4 with `--tables-gpu` and `--snapshots`, 2026-12-19, NVIDIA's checkpoint and the
DFlash 2 drafter). `--plan` reads only the model files' headers and does no GPU work: the numbers are what the start
would take. Where a running server was checked, the text says so. Numbers for 64 GB machines are **computed** from
these: no such machine has been tested. For the DGX Spark there is one user's report (below).

GiB = 2^30 bytes, as `--plan` and the server's log count. The NVIDIA app and Task Manager say "GB" for the same unit.

## How the memory is split

### Windows (RTX Spark laptops)

The GPU has no memory of its own. At boot a part of the main memory becomes the **GPU share** (NVIDIA app:
*System > Advanced > GPU memory*; Task Manager: "Dedicated GPU memory"). Windows keeps the rest. The server uses both:

- **The device block, in the GPU share.** One allocation made at start: the weights (21.7 GiB), the engine's buffers
  (row buffers, prompt chunk buffers, per-slot state, the drafter's buffers, 2.3-2.7 GiB) and the **KV pool**, the
  conversation cache's memory. The vision tower and its picture cache (1.6 GiB) are allocated before it, also in the
  share. The display and the driver keep about 1.2-2.3 GiB of the share, and the plan leaves room for the CUDA graphs.
- **Pinned Windows memory, mapped for the GPU.** Memory the GPU reads over the bus: the **gather tables** (the token
  embedding, the n-gram table of the PLE layer, the drafter's two codebooks: 20.26 GiB; each token reads only a few
  rows of them), the **snapshot pool** (74.4 MiB per entry, below), the conversation cache's **host tier**
  (`--host-cache-gib`, off by default) and small **buffers** (the loader's read ring, the token history: ~0.17 GiB).

Pinned memory has two limits, and the start is refused when either is short:

1. **Free RAM.** Pinned pages cannot be paged out: only what Windows can hand over at once counts.
2. **Shared GPU memory** (Task Manager: "Shared GPU memory"). Windows lets the GPU map only a fixed part of its own
   RAM, and all pinned memory has to fit in it. On this laptop that is three quarters (46.5 of 62.5 GiB); on a 64 GB
   laptop a user saw half: **15.4 of 30.7 GiB**; on a 128 GB machine with a 96 GiB share, about 15 of 30.5 GiB.

This laptop with the server's defaults (64 GiB share): 41.9 GiB in the share (block 40.3, vision 1.6) and 25.1 GiB
pinned (tables 20.3, 64 snapshots 4.7, buffers 0.2), of the 62.5 GiB Windows has.

### Linux (DGX Spark)

The DGX Spark has the same chip with **unified memory**: Linux and the GPU take their memory from one pool of 128 GB,
and there is no share to set. The server plans the block and the pinned memory against the one free figure
(MemAvailable): the pinned memory first at its usual size, the block with the KV pool from the rest; when memory is
short the KV pool gives way first. `--tables-gpu` changes nothing there: both places are the same memory.

The first DGX Spark report ([issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6), one run; a Dell GB10,
DGX OS 7.5.0, server 0.4.5 with the installer's defaults, 8 slots and 196,608 tokens of context): MemTotal 121.6 GiB,
116 GiB free at the start; the plan put 40.24 GiB in the device block and 25.07 GiB in pinned memory, 65.3 GiB in
all. CmaTotal was 0, so the kernel's CMA area did not limit the pinned memory, and the start said `unified memory`
(docs/linux.md, "The first run on a DGX Spark").

## What every option costs

The base start: the server's defaults with a fixed conversation cache, so that each option shows its own cost instead
of moving the automatic pool: `nibbler.exe --kv-gib 8` (context 524,288, 8 slots, 16-bit cache, pictures on, 32
snapshots). It needs **33.95 GiB in the GPU share** (weights 21.69; engine 10.66, of it the KV pool 8.00; vision
1.60) and **22.76 GiB pinned** (tables 20.26, snapshots 2.33, buffers 0.17). Each row changes one thing against it.

| Option (settings.json key; Nibbler App) | What it does | GPU share | Pinned RAM |
| --- | --- | --- | --- |
| `--ctx N` (`ctx`; Context length) | the longest conversation per slot (default 524,288) | 131,072: -0.13 GiB; 1,048,576: +0.17 GiB (prompt buffers) | ±0.02 GiB (token history: 4 B per token and slot) |
| `--slots N` (`slots`; Requests at once) | requests served at once (default 8) | 1: -0.60 GiB; 4: -0.35 GiB (per-slot state) | -0.01 GiB |
| `--kv-gib G` (`kvGib`; Conversation cache) | the KV pool's size; 0 = auto (below) | exactly G (4: -4.00; 16: +8.00) | 0 |
| `--kv8` (`kv8`; 8-bit conversation cache) | the cache as 8-bit codes | 0: the pool holds 1.86x the tokens (8 GiB: 735,232 instead of 394,752) | 0 |
| `--qsa-key16` (`qsaKey16`; Faster writing in long conversations) | a 16-bit copy of the attention's index keys | 0: taken from the pool, 3 % fewer tokens (382,976) | 0 |
| `--snapshots N` (`snapshots`) | the snapshot pool's entries; auto by default (below) | 0: -0.06 GiB (staging) | 74.4 MiB each: 0: -2.33; 8: -1.75; 64: +2.33 GiB |
| `--no-vision` (`images: false`; Pictures and videos) | no vision tower, no picture cache | -1.60 GiB | 0 |
| `--image-max-pixels N` (`imageMaxPixels`; Largest picture) | the largest picture (default 4,194,304) | 1,048,576: -0.20 GiB (tower workspace) | 0 |
| `--image-cache-mib N` (`imageCacheMib`; Picture cache) | the cache of encoded pictures (default 512) | 2,048: +1.50 GiB | 0 |
| `--prompt-chunk 16384` (`promptChunk`; Larger prompt chunks) | prompts read in 16K-token chunks | +1.02 GiB | 0 |
| `--copy-wide 128` (`copyWide`; Wide copy rounds) | up to 128 rows per round after a copy from the prompt | +0.59 GiB (row buffers, PLE rings) | +0.09 GiB (larger snapshots) |
| `--host-cache-gib G` (`hostCacheGib`; Keep evicted conversations in RAM) | conversations the GPU pool evicts kept in RAM | 0 | exactly G (8: +8.00) |
| `--tables-gpu` (`tablesGpu`), **experimental** | the gather tables in the GPU share instead of pinned RAM | +20.26 GiB | -20.26 GiB |
| `--snap-stride N` (`snapStride`; Fast follow-up questions on long documents) | more snapshots along long reads | 0 | 0 (the same pool; the auto pool takes half as many entries again, 96 instead of 64, when the room allows) |
| `--prompt-slice-ms N` (`promptSliceMs`) | how long a prompt read goes on between two rounds of the writers | 0 | 0 |
| `--prompt-r16`, `--prompt-hc2`, `--prompt-gdnc`, `--prompt-a16`, `--no-prompt-k4x2`, `--prompt-k8-min N`, `NIBBLER_PROMPT_K8` | how prompts are read | 0 | 0 |

The environment variables with an option of the same meaning cost what the option costs: `NIBBLER_SNAPSHOTS`
(`--snapshots` wins when both are given), `NIBBLER_QSA_KEY16`, `NIBBLER_COPY_WIDE`, `NIBBLER_HOST_CACHE_GIB`,
`NIBBLER_TABLES_GPU`, `NIBBLER_KV8`. No memory cost: `--host`, `--port`, `--alias`, `--api-key`, `--build-info`,
`--late-system-as-user`, `--answer-room`, `--thinking-loop`, `--allowed-host`, `--trusted-origin`,
`--no-image-fetch`, `--models`, `--model-dir`, `--drafter-dir`, `--w4-file`.

### Snapshots: what they are for

The conversation cache keeps finished conversations in the KV pool, so that the next turn of a conversation reads only
its new tokens. The KV pages alone are not enough to go on: the model's 30 linear-attention layers carry a state that
is not in the pages. A **snapshot** saves that state (with the attention's TAIL, the PLE ring and the drafter's ring)
at a restart point, 74.4 MiB in pinned RAM. A conversation resumes only from a snapshot: in ~60 ms instead of reading
its whole prompt again (a 47K-token conversation: 6.3 s). Each conversation keeps up to 4 (its root and its newest);
when the pool is full, the least recently used idle conversation gives its entries up, and with them the whole
conversation: its next turn reads everything again. So the pool needs room for 4 per conversation that should stay.

| `--snapshots` | Pinned RAM | What it means |
| --- | --- | --- |
| 0 | 0 | no conversation cache: every turn reads its whole conversation again |
| 8 | 0.58 GiB | a few conversations stay resumable (2 to 8, by their number of snapshots) |
| 32 (auto, usual) | 2.33 GiB | the default when the KV pool is 4 GiB or less |
| 64 (auto, with room) | 4.65 GiB | auto takes it when the KV pool is larger than 4 GiB (auto or `--kv-gib`) and the pinned room has 4 GiB to spare (this laptop's defaults) |
| 8 per slot, 1.5x with `--snap-stride` (auto, with room) | 96: 6.98 GiB, 128: 9.30 GiB | since 2026-12-20 the same rule takes 8 per slot (at least 64, at most 128) and half as many again with `--snap-stride`, in steps of 16 down to what the pinned room allows: 8 slots with `--snap-stride` get 96, 16 slots 128 |

### Which `--plan` field belongs to which option

`--plan` prints one line of JSON; its `need` object holds every part on its own (bytes), so a settings page can show
what each setting costs:

| Field | What | Changed by |
| --- | --- | --- |
| `device` | all of it in the GPU share: the block and the vision tower | everything below |
| `deviceWeights` | the weights in the block (with `deviceTables`) | `--tables-gpu` (+20.26 GiB) |
| `deviceTables` | of `deviceWeights`: the gather tables (0 unless `--tables-gpu`) | `--tables-gpu` |
| `deviceEngine` | the block less the weights: the `engine*` fields + 16 MiB | the options below |
| `engineRows` | row buffers and scratch of the decode rounds | `--copy-wide` |
| `enginePrompt` | prompt chunk buffers | `--prompt-chunk`, `--ctx` (a little), `--snapshots 0` (-0.06 GiB staging) |
| `engineSlots` | per-slot state (linear attention states, PLE rings, TAIL, drafter rings) | `--slots`, `--copy-wide` |
| `engineDrafter` | the drafter's buffers | `--slots` (a little) |
| `engineKvPool` | the KV pool's pages | `--kv-gib`, or the auto pool (anything else in the share moves it) |
| `engineKey16` | Key16's copy, taken from inside `--kv-gib` | `--qsa-key16` |
| `engineOther` | the rest (0 today) | - |
| `deviceVision` | the vision tower and its picture cache | `--no-vision`, `--image-max-pixels`, `--image-cache-mib` |
| `pinned` | all pinned memory | everything below |
| `pinnedTables` | the gather tables (0 with `--tables-gpu`) | `--tables-gpu` |
| `pinnedSnapshots` | the snapshot pool | `--snapshots`, the auto rule, `--copy-wide` (entry size) |
| `pinnedHostTier` | the host tier | `--host-cache-gib` |
| `pinnedBuffers` | read ring, token history, small buffers | `--ctx` x `--slots` |

`plan.kvGib` / `plan.kvTokens`: the pool's size and its tokens (`--kv8`, `--qsa-key16`); `plan.snapshots` /
`plan.snapshotsAuto`: the snapshot pool. `deviceTables` and the `engine*` fields are new (2026-12-19); every other
field keeps its meaning.

**`--plan` while a server runs.** The plan works from what Windows says is free now. Up to 0.4.5 a running Nibbler
server's memory therefore counted as another program's: with the defaults' server running on this laptop, `--plan` for
the same defaults said `ok: false` ("only 17.5 GiB of the 64.0 GiB share are free (other programs hold 46.5 GiB)"),
chose a 1 GiB pool and 8 snapshots, and gave share advice that was wrong in that case ("at most 62 GB": the running
server's pinned memory looked like RAM Windows' programs hold). Since 2026-12-20 `--plan` looks for a nibbler server
on the port the start would take (the TCP table's listener on `--port`, its program `nibbler.exe`): the start would
replace it, so its memory counts as free. Windows' counters for that process on the NVIDIA adapter (`\GPU Process
Memory(pid_N_*)`, Dedicated and Shared Usage) are taken off the used share and the used shared GPU memory; the shared
part (its pinned memory) and the rest of its resident RAM (working set less shared usage) are added to the free RAM.
The plan, `ok` and the advice are then those of the machine with the server stopped, the `system` figures are the
adjusted ones, and `system.runningServer` says so: `pid`, `port`, `counted` (true), `device`, `pinned` and `ram` (the
bytes given back). A server on another port is another program (both would run). Measured 2026-12-20 with the
defaults' server (192K, 8 slots) on port 8095: `--plan` on 8095 gave back 46.3 GB of share, 27.0 GB of shared memory
and 1.2 GB of other RAM, and said used share 1.268 GB, used shared memory 29 MB, free RAM 51.51 GB; the same `--plan`
3 s after the server was stopped read 1.268 GB, 29 MB and 51.90 GB, and both chose the same plan (`ok`, 16 GiB pool, 64
snapshots). `--plan` on 8096 beside the server was refused (1 GiB pool, 8 snapshots, "at most 62 GB" advice).

Linux finds the server too (`/proc/net/tcp` and `tcp6`, the socket's process, its `comm`), but no file of `/proc` or
`/sys` holds a process's GPU memory (only NVML counts it, and NVML is not linked). So `--plan` asks the server: since
0.4.7 `GET /health` has `"memory": {"device": N, "pinned": N}`, the server's own count of its allocations
(`gpu::held`: the engine's device block and its pinned mapped memory, the vision tower's weights, workspace and
embedding cache). `--plan` sends it to the address the server listens on (the loopback for `0.0.0.0` and `::`), 1 s at
most; `/health` needs no API key. `ram` is the server's `RssAnon` (`/proc/<pid>/status`: its anonymous pages, which
end with it; the model files it read stay in the page cache, which `MemAvailable` counts as free already), less the
pinned bytes and less the device bytes where `RssAnon` holds them (the driver's business; nothing is counted twice:
the server's own heap is about 1 GB, the pinned memory GBs, the device block tens of GB). On the DGX Spark the three
come out of the one pool, `MemAvailable`, and all three are given back (`without_server`, unified); under WSL the
device bytes are the Windows host's (the share's use is not known to `--plan` there, 0) and the pinned memory and
`ram` come back as free RAM. Not counted: what CUDA keeps for itself (the context, modules, graphs; Windows' counters
include it), so the Linux figures give back a little less than the server held. An older server (0.4.6 and before:
no `memory`) or one that does not answer within the second keeps `counted` false, and its memory stays counted as
used: there `ok`, the auto choices and the advice need the server stopped. Windows is unchanged (its counters, not
`/health`). The installer's check says when a Nibbler runs.

## Defaults and automatic choices

- **The KV pool (`--kv-gib 0`, the default): auto.** It starts at 4 GiB and takes what is free in the share above the
  block and a 6 GiB reserve, up to 16 GiB: a 32 GiB share keeps about 4 GiB, a 64 GiB share 16 GiB (789,504 tokens
  with the 16-bit cache). When even 4 GiB do not fit it gives way down to 1 GiB. A set `--kv-gib` is kept or refused.
- **The snapshot pool (`--snapshots auto`, the default): auto.** 32 entries; 64 when the auto pool grew above 4 GiB
  and the pinned total still leaves 4 GiB of both the free RAM and the free shared GPU memory; fewer, down to 8, when
  the pinned room is short. A set number is kept or refused.
- **The retry.** A start with automatic pools that runs out of memory in a CUDA allocation is tried again, at most
  twice, with smaller pools. A refusal by the plan itself is final.
- **The refusal** is one sentence with the numbers and what to do: close programs, change the GPU share in the NVIDIA
  app (with the range that fits), lower `kvGib` or `hostCacheGib`, or, when the pinned memory is what is short and the
  tables would fit in the share, start with `--tables-gpu` (experimental).

## 64 GB machines (experimental)

Not tested on a 64 GB machine: this section is computed from this laptop's `--plan` numbers and one user's report
(server 0.4.4, a 64 GB RTX Spark laptop). `--tables-gpu` is off by default.

**What fails today.** With a 32 GiB share Windows has 30.7 GiB and lets the GPU map 15.4 GiB of it. The smallest
start (`--ctx 32768 --slots 1 --kv8 --kv-gib 0.45 --no-vision --snapshots 0`) needs 23.97 GiB in the share, which
fits, but 20.41 GiB pinned, 20.26 GiB of it the tables: more than the GPU can map. A larger share leaves Windows less
RAM and the GPU even less to map; a smaller one does not hold the block. No split of 64 GB holds both.

**With `--tables-gpu`** the tables go into the share. That needs a **48 GB share** (the plan's range on that machine:
48 to about 53 GB):

| 64 GB machine | Windows RAM (mappable) | Tables pinned | `--tables-gpu` |
| --- | --- | --- | --- |
| 32 GiB share (as reported) | 30.7 GiB (15.4) | refused: 20.4 GiB pinned > 15.4 | refused: 44.2 GiB > 30.8 free in the share |
| 48 GiB share | ~14.7 GiB (~7.4) | refused: 20.4 GiB pinned > 7.4 | **fits** (smallest start: 44.2 of ~46.8 GiB free, 0.2 GiB pinned) |

**Suggested start for 64 GB** (computed): set the NVIDIA app's GPU memory to 48 GB, restart, then

```
nibbler.exe --tables-gpu --ctx 65536 --slots 1 --kv8 --kv-gib 1 --no-vision --snapshots 8
```

or in settings.json (`%LOCALAPPDATA%\Nibbler\settings.json`; on Linux the installation's settings.json):

```json
{ "tablesGpu": true, "ctx": 65536, "slots": 1, "kv8": true, "kvGib": 1, "images": false, "snapshots": 8 }
```

`--plan` for it on this laptop: **44.85 GiB in the share** (weights with tables 41.95, engine 2.90 with the 1 GiB pool
= 91,904 tokens) and **0.74 GiB pinned** (8 snapshots 0.58, buffers 0.16). On the 64 GB machine with a 48 GiB share
(1.2 GiB held by the display): 1.9 GiB of the share to spare; 32 snapshots (2.48 GiB pinned) would fit too. The
smallest start with `--tables-gpu` ran on this laptop: the share's use grew by 44.3 GiB in all (block, CUDA context,
graphs). Windows keeps ~14.7 GiB for itself and its programs.

What one gives up against a 128 GB machine: 64K tokens of context instead of 512K, one request at a time instead of 8,
no pictures, a conversation cache of 92K tokens and 8 resume points instead of 790K and 64. Speed is the same: the
tables are read from the share as fast as from pinned RAM (measured below).

`nibbler.exe --plan` with the same options says before a start whether it fits and, if not, what to change; the start
refuses with the same sentence.

**Measured on this laptop (128 GB, 64 GiB share), `--tables-gpu` against tables pinned**, the server's defaults, one
greedy coding request (1,536 tokens) and one 32K-token read per run, A B B A in one session: writing 227.8 / 236.4
tok/s pinned, 246.1 / 238.6 with `--tables-gpu`; reading 6,407 / 6,284 tok/s pinned, 6,616 / 6,389 with it. The same
tokens in all four runs, and in the smallest start with and without the option.

## Which settings for which machine

| Machine | GPU share | Settings | In the share / pinned |
| --- | --- | --- | --- |
| 64 GB RTX Spark laptop (experimental, computed) | 48 GB | `--tables-gpu --ctx 65536 --slots 1 --kv8 --kv-gib 1 --no-vision --snapshots 8` | 44.9 / 0.7 GiB |
| 128 GB RTX Spark laptop | 64 GB (32-80 GB fit) | the defaults (auto: 16 GiB cache, 64 snapshots) | 41.9 / 25.1 GiB |
| 128 GB with a 96 GB share | lower it to at most 80 GB; or keep it and add `--tables-gpu` (experimental) | the defaults | at 96 GB with `--tables-gpu`: 61 / 5 GiB |
| DGX Spark (Linux; one user's report) | none: one pool | the defaults (`--tables-gpu` changes nothing) | 40.24 / 25.07 GiB of the pool (8 slots, 196,608 context; 116 GiB free) |
