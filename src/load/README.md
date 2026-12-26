# src/load - the original safetensors into their places

Library target `fp4_load` (needs `fp4_gpu`, `fp4_model`). Reads the checkpoint's own safetensors files (main model and
DFlash 2 drafter; design F5: no converter, no derived file) with unbuffered overlapped reads into a ring of pinned
mapped buffers, and lets one GPU kernel per 4 MiB block put every tensor piece where design A9 says, permuting the
routed experts into fragment order on the way (design F1). Tests: `tests/load` (`load_placement`, `load_tensors`).
Build: `build.cmd <name> src/json+src/gpu+src/model+src/load+tests/load`.

## Interface (`src/load/loader.h`, namespace `fp4::load`)

```cpp
auto plan  = fp4::load::make_plan(options);                         // headers only, ~0.08 s
auto arena = fp4::gpu::Arena::create(plan->device_bytes() + rest);   // the weights' block first (F2)
auto w     = fp4::load::load(std::move(*plan), **arena, stream);     // ~5.2-6.6 s
```

| What | Meaning |
|---|---|
| `LoadOptions` | `main_dir`, `drafter_dir` (empty: no drafter), `slots` = pinned read buffers (24), `in_flight` = reads in flight (16), `block_bytes` (4 MiB). |
| `make_plan(options)` | Configs, both tensor indexes, the placement of every tensor (`Placed`), the regions, the read blocks (`Chunk`) and the pieces (`Piece`: the part of one tensor inside one block). Checks every expert tensor's dtype and shape, that all 40 x 256 x 12 are present once, and all 128 n-gram shards. `device_bytes()`, `mapped_bytes()`, `read_bytes()`. |
| `load(plan, arena, stream)` | Device regions from the arena (first, one pass), mapped regions (`cudaHostAlloc`), read ring, the read loop, host copies. Returns `Weights` with `LoadStats` (times per step, GB/s). |
| `Weights::find(name)`, `find_drafter(name)` | `WeightRef{info, where, layout, ptr, host}`: `ptr` is the address kernels use; `host` the CPU address for mapped tensors, the expert scalars and the small constants (I64 PLE hash constants, the n-gram `weight_scale`). |
| `Weights::experts(layer)` | `ExpertLayer`: `codes`, `scales` (device), `scale2`, `input_scale` (device f32 [256][3]: gate, up, down) and their host copies, strides and offsets (below). |
| `Weights::matrix(name)` | `model::MatrixDesc` of a 2-D BF16 tensor or of an expert's `*_proj.weight` (`nvfp4_frag`, with scales and `weight_scale_2`). |
| `src/load/fragment.h` | `frag_code_word(row, cb, K)` and `frag_scale_byte(row, blk, K)`: the layouts, host and device. |

## Placement (design A9) and layout

| Tensors | Where | Layout | Bytes |
|---|---|---|---:|
| BF16 dense of the main model (attention, GDN, HC, router, shared experts, PLE dense, norms, head) + I64/F32 constants | device region "dense" | as stored, each 256-aligned | 4,633,598,464 |
| routed expert codes, 40 x 256 experts | device "expert codes" | fragment order; per expert: gate rows then up rows (= the fused 1024 x 2048 gate_up matrix), then down | 16,106,127,360 |
| routed expert block scales | device "expert scales" | K3 scale order, same expert order | 2,013,265,920 |
| `weight_scale_2`, `input_scale` | device, f32 [40][256][3] each | gathered | 122,880 x 2 |
| drafter without codebooks | device "drafter" | as stored | 536,037,888 |
| `embed_tokens` | mapped host | as stored | 1,017,118,720 |
| n-gram shards 0..127 | mapped host, one table | joined in numeric shard order (the files hold them in name order: 0, 1, 10, 11, ...) | 20,480,458,752 |
| drafter `predecessor_codebook`, `successor_codebook` | mapped host, one allocation each | as stored | 127,139,840 x 2 |
| `model.visual.*`, `mtp.*` (364 tensors) | not loaded (design 16) | | |
| read ring 24 x 4 MiB, piece tables | mapped host | | 100,663,296 + 11 MiB |

`LoadOptions::tables_device` (engine `tables_gpu`, server `--tables-gpu`, experimental, 2026-12-19) places the three
"mapped host" rows above in device regions of their own instead ("tables: ...", after the others, so the rest keeps
its offsets): device 45,041,132,544 B, mapped only the ring. Only kernels read them; one copy either way.

Device total 23,289,275,392 B = 21.690 GiB: exactly the design's 22,753,225,244 B of text weights without the
embedding plus 536,037,888 B of drafter, plus 12,260 B of alignment. Mapped 20.258 GiB of weights.

**Fragment order** (design F1, lab/mma; `fragment.h` has the full comment). Codes: tile (16 rows) x step (64 columns)
is 512 contiguous bytes; lane `l = 4g + t` owns bytes `16 l .. 16 l + 15` = `{a0, a1, a2, a3}` = stored bytes
`[r0+g][32s+4t..]`, `[r0+g+8][32s+4t..]`, `[r0+g][32s+16+4t..]`, `[r0+g+8][32s+16+4t..]`; address
`((tile * K/64 + s) * 32 + l) * 16`. Scales ("the matching order"): the K3 word of lab/stream, `{S[g][4s+lo],
S[g][4s+2+lo], S[g+8][4s+lo], S[g+8][4s+2+lo]}` with `lo = t >> 1`, four steps per 16-byte entry so one 16-byte load
serves 4 steps; quad (tile, q) is 256 contiguous bytes, entry `2g + lo`, word `s & 3`. Lab/stream interleaved codes
and scales per group of G steps; here codes and scales are separate arrays (`MatrixDesc::w`, `scale`), and a tile is
contiguous in both, so a kernel may take any G. Expert e of a layer: codes at `e * 1,572,864` (down at +1,048,576),
scales at `e * 196,608` (down at +131,072).

## The n-gram table in 5 or 4 bits (`LoadOptions::ngram_bits`, engine `--ngram-bits`, 2026-12-26)

The PLE n-gram table (160,003,584 rows of 128 E4M3 values) is converted row by row while it is read: 84 or 72
bytes a row, 12.52 or 10.73 instead of 19.07 GiB. There is no side file and the E4M3 form is never in memory as a whole:
a 4 MiB read block goes through `ngram_codes_kernel` (convert.cu) straight into the table's place, pinned RAM or, with
`tables_device`, the block.

**The code** (`ngram_codes.h`; since levers 92 and 93, 2026-12-26). One scale byte per 32 (5 bits) or 16 values (4 bits):
64 scales `60 * 2^(-k/16)`, a sign, and one of two sets of code values, denser near 0 and not symmetric. The scale, sign
and set with the least squared error of the 64 worth trying are taken, then the nearest codes. The code values are
written out for each of the 16 scales of an octave instead of being one shape times the scale: the values to code are
E4M3, 8 steps to the octave, and codes that lie on those steps cost nothing (a quarter of all values are kept exactly in 5
bits). That is what makes up for the coarser scale in 5 bits; a table of 256 free sets would be no better.

Chosen on the rows real text uses: 100,396 positions of the gate's texts, wikitext-2 and this repo's
`src/`, 796,935 distinct rows, each weighted by its use; the squared error of `e` (the 2,048 values a token gets) against
Qwen's BF16 table, relative to `e`'s energy:

| Table | scale per | bytes per row | error | dB |
|---|---|---|---|---|
| E4M3 as shipped | (one for all) | 128 | 0.0007 | -31.6 |
| NVFP4, scale from the largest value | 16 | 72 | 0.0096 | -20.2 |
| NVIDIA's own (Qwen4-35B-A3B-FP4-Local; from BF16) | 16 | 72 | 0.0091 | -20.4 |
| NVFP4, scale searched | 16 / 32 | 72 / 68 | 0.0081 / 0.0095 | -20.9 / -20.2 |
| int4 -7..7, scale searched | 16 | 72 | 0.0076 | -21.2 |
| int4 -8..7 with a sign, searched | 16 / 32 / 128 | 72 / 68 / 65 | 0.0062 / 0.0078 / 0.0104 | -22.1 / -21.1 / -19.8 |
| own 16 values, E4M3 scale, searched | 16 / 32 | 72 / 68 | 0.0051 / 0.0064 | -22.9 / -21.9 |
| own 16 values, 64 scales and a sign (the first 4-bit form) | 16 | 72 | 0.0047 | -23.3 |
| two sets of 16 values, 64 scales and a sign | 16 | 72 | 0.0043 | -23.7 |
| **the same, values per scale of the octave: the 4-bit form** | 16 | 72 | **0.0041** | -23.9 |
| the same | 32 | 68 | 0.0055 | -22.6 |
| 22 own values (4.5 bits), 64 scales and a sign | 16 | 80 | 0.0028 | -25.6 |
| 32 own values (5 bits), 64 scales and a sign (the first 5-bit form) | 16 | 88 | 0.0016 | -28.0 |
| the same with fewer scales | 32 / 64 | 84 / 82 | 0.0019 / 0.0022 | -27.2 / -26.5 |
| two sets of 32 values, 64 scales and a sign | 16 / 32 | 88 / 84 | 0.0014 / 0.0018 | -28.4 / -27.4 |
| **the same, values per scale of the octave: the 5-bit form** | 32 | 84 | **0.0016** | -28.0 |
| the same | 16 / 64 | 88 / 82 | 0.0012 / 0.0019 | -29.2 / -27.2 |

So less than half of NVFP4's error at the same size, and against the E4M3 table 0.0034 (4 bits; the first form 0.0040)
and 0.0009 (5; both forms). The values are fitted to 40,000 (4 bits) and 80,000 rows (5) of the table. The table leaves nothing else to use: its values are close to white noise (row energies within 0.2 dB, a
decorrelating transform per head 0.1-0.2 dB). What it does to the model: src/engine/README "N-gram
table in 5 or 4 bits".

- The conversion takes 269-361 us per 4 MiB block in 5 bits (11.6-15.6 GB/s) and 238-242 us in 4 (17.5 GB/s; the first
  forms 360 in either width), the disk 370-450 us (9-11 GB/s): the load waits 0.000-0.004 s for it. Four candidates per
  scale (two sets, two signs) cost no more than the two before: their errors lie together, one 16-byte load for the four.
- Load of model and drafter (`load_tensors`, two runs each, beside other work on the machine): 5.0 and 5.5 s (5 bits), 5.9
  and 4.4 s (4 bits), the table as shipped 5.7 s (1 run). The differences are the pinning (0.4-1.3 s) and the disk.
- The search tables go to the GPU on the load's own stream. The first version used a plain `cudaMemcpy`, for which that
  stream does not wait (src/engine/README "Host writes and stream order (audit)"): `load_tensors`' own launch of the
  kernel read zeros and wrote zeros, every time; the rows of the loads themselves were right in every run checked.
- A row is never cut: a read block that would end inside one ends before it, the next begins at that row's 4 KiB page
  (10,748 instead of 10,743 blocks; without the option the plan is the same as before).
- `load_tensors --ngram-bits 5|4` compares the converted rows (ends of every shard, every block border, 64 random rows per
  shard) with the files: every code is the nearest of its
  scale byte, 3 of 72,856 blocks (5 bits) and 375 of 145,712 (4) have a scale byte nearer by more than 0.01 % (only 16 of
  the 64 scales are tried), the kernel launched alone gives the load's bytes, and every other tensor equals the files
  (470,424 checks).

## How it reads

- Unbuffered (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`), one completion port, 4 MiB reads aligned to 4096 into
  pinned mapped buffers. Needed tensors closer than 1 MiB are read as one span; the vision and MTP tensors are
  skipped. 45.04 GB in 10,743 reads (the main model's 43.6 GiB minus vision/MTP, plus the drafter).
- Each completed buffer gets a piece table (pinned mapped, written by the CPU) and one conversion kernel (96 CTAs x
  256 threads walk all pieces; copies use 16-, 8- or 4-byte words as the addresses allow, the FP4 layouts move 4-byte
  words or 2-byte scale pairs). The GPU reads the buffer through its mapped address: no separate upload copy.
- 24 buffers, 16 reads in flight: the 8 others wait for their kernel, so the disk never waits for the GPU
  (waited 0.000-0.008 s per load).
- Mapped regions are allocated before the reads, not on a helper thread: `cudaHostAlloc` of 19 GiB blocks other CUDA
  calls of the process for 0.6 s (measured: the helper version overlapped nothing). Linux pins them another way
  (below).
- The engine's arena may still be writing its block when the load begins (`Arena::create(bytes, commit_later)`,
  lever 38, src/engine README "Start-up overlap"): the GPU commits the block while the mapped regions are pinned.
  `load()` calls `arena.settle()` after the first reads are submitted, before the first conversion kernel (load step
  `block written`, only when it had to wait; 1-12 ms in the user's 32-slot start).
- Unbuffered reads bypass the Windows file cache, so there is no warm load: every load reads the SSD. Two loads in a
  row (and loads right after `load_tensors` filled the cache with 6.4 GB) were within the same spread.

## Measured (2026-12-08, Basalt stopped, GPU otherwise idle; each line one full load of main + drafter)

| Setting (buffers / in flight / block) | Load (s) | GB/s end to end | GB/s while reading |
|---|---|---|---|
| 24 / 16 / 4 MiB (default) | 5.59, 5.81, 5.30, 5.24 | 8.06, 7.76, 8.51, 8.60 | 9.07, 8.66, 9.70, 9.79 |
| 16 / 12 / 4 MiB | 5.95, 6.59, 5.73 | 7.57, 6.83, 7.86 | 8.50, 7.54, 9.01 |
| 32 / 24 / 4 MiB | 5.64 | 7.99 | 8.95 |
| 48 / 32 / 2 MiB | 5.79, 5.40 | 7.78, 8.34 | 8.80, 9.41 |
| 16 / 12 / 8 MiB | 7.74 | 5.82 | 6.32 |

- Load = from the first allocation to the last byte converted: 0.6 s pinning the mapped regions, then reading. Before
  it: plan 0.08 s and `Arena::create` 0.57 s (cudaMalloc + commit of 21.69 GiB). Design estimate: < 10 s warm.
  Since lever 38 (2026-12-23) the commit (1.1 s for the 44 GiB block of a 32-slot start) runs beside the pinning,
  and the side file's hash beside the whole start: the engine's start 8.93 -> 7.45 s (src/engine README "Start-up
  overlap").
- The disk is the limit: 8.7-9.8 GB/s while reading with the default, against 10-14 GB/s for a bare read benchmark
  (S15 2.5) and 4.4 GB/s for Basalt's loader. The settings differ by less than their run-to-run spread.
- Process exit frees 42 GiB: ~2-3 s (whole `load_placement` run 9.7 s wall, `load_tensors` 25.9 s).

## Not done here

- Stage-2 formats (design A6) are not converted here: the engine converts K8 (int8 rows) in place right after the
  load (src/engine `convert_stage2`, M7), staging through the KV pool. Two-plane head and E4M3 HC: not yet.
- No K1 scale layout (only needed if M-A picks calibrated A4).
- No partial loads or a cache file; the vision and MTP weights are never read.

## Linux (DGX Spark; WSL for development)

`reader_linux.cpp` is the read queue there: the files opened with `O_DIRECT` (the page cache and the GPU's memory are
one pool on the DGX Spark) and a thread per request that calls `pread` straight into the pinned ring. The load report
has a line `read path:` (`ReadQueue::how()`, `LoadStats::read_path`). Three things can change the path:

- the file system refuses `O_DIRECT` (at open or at the first read, `EINVAL`): the file is read through the page cache
  and each block dropped from it after the read (`POSIX_FADV_DONTNEED`, the whole file again at close);
- the kernel cannot pin the ring for direct I/O (`EFAULT`): every thread reads into a bounce buffer of its own and
  copies. `load_reader` forces this with a read-only ring. Whether pinned CUDA memory needs it on a DGX Spark is not
  known; under WSL it does not;
- `ENOMEM` from a read is waited out (20 ms, at most 100 times a request).

Measured under WSL (2026-12-19, the checkpoint on a Windows drive seen through 9p, `/mnt/d`): `O_DIRECT` is taken, the
page cache does not grow, and the queue reads 0.27 GB/s (16 in flight; one `dd` 0.07-0.17 GB/s). A full load of main
model and drafter: **179 s and 194 s** (reads 165 and 183 s, `cudaHostAlloc` of the 20.3 GiB mapped regions 11-14 s);
Windows the same day 5.2-5.7 s. The 30.5 GiB of the WSL VM are just enough beside the 20.4 GiB of pinned memory: the
first of three loads, before the wait above was written, ended in an `ENOMEM` (9p could not get 64 KiB in one
piece); the two after it did not meet one. Nothing here ran on a DGX Spark.

**Pinning on Linux** (issues #6/#7: on a DGX Spark one `cudaHostAlloc` of the 20.3 GiB mapped regions took 6.5 s of a
9.9 s load, the reads 3.5 s). `Arena::mapped` maps anonymous memory there, faults its pages in on up to 16 threads
and pins it with one `cudaHostRegister` (src/gpu/arena.h; `NIBBLER_PIN_MODE=alloc` brings back `cudaHostAlloc`).
lab/pin, 20 GiB under WSL, A B B A: 1.7-1.9 s against 7.0-10.0 s, and the GPU reads the memory as fast. By
default (since 0.4.8; `NIBBLER_PIN_OVERLAP=0` turns it off) a helper thread pins while the loop reads the chunks that fill only device
regions; the chunks with a piece in a mapped region come after them and wait for it (`LoadStats::pin_wait_s`). Only
the faulting-in overlaps: `cudaHostRegister` holds the process's other CUDA calls while it runs (lab/pin `overlap`).
The load report has a line `pinning:` (`LoadStats::pin_how`). Measured under WSL (2026-12-20, other jobs holding much
of Windows' RAM at times): pinning the 20.26 GiB took 7.24 s (`load_tensors`, right after a build), 2.30 s
(`load_placement`), 3.66 s beside the reads (`load_tensors` with `NIBBLER_PIN_OVERLAP=1`, the reads waited 0 s for it)
and 11.77 s (a server start); the VM gets every fresh page from Windows, so the figure moves with Windows' memory.
Every check of `load_tensors` passed in both orders of the chunks, and `load_placement` found every mapped region to
be pinned host memory. Those tests do not pin their main thread; the server does (`pin_launch_thread`, one core,
before the load), and until 2026-12-23 every thread the start made inherited that one core: the 16 fault-in threads,
the pinning helper and the reader threads (the 11.77 s above was a server start). They call
`gpu::unpin_helper_thread()` now (src/gpu README, Linux). On a GB10 (issue #6, ~1 GB/s disk, two starts each) the overlap hid the 4.3-5.8 s of pinning:
start 49.7-49.8 s against 52.6-53.7 s pinning first; hence the default.
