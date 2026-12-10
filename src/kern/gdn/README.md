# src/kern/gdn - Gated DeltaNet kernels (spec 02, design A2)

Everything of a linear-attention layer (30 of the 40 layers) between its input products and `out_proj`. The products
(`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`) belong to the prod family; these kernels take their
f32 outputs and give `out_proj` its f32 input r. Library `fp4_kern_gdn`, header `gdn.h`, tests `tests/kern/gdn`.

## Kernels

| Call | Grid | Does |
| --- | --- | --- |
| `prep(L, rows_cap, s)` | (8, rows_cap) x 256 | per row: 4-tap causal conv over (hist, the slot's pending rows, earlier window rows), SiLU, L2 norm of q and k (eps on the sum), q scale 128^-0.5, gates beta = sigmoid(b), dec = exp(-exp(A_log) * softplus(a + dt_bias)) with `w > 20 ? w : log1p(exp(w))`. Writes the staged row (kn, v, dec, beta, and the raw m unless the slot is in place) and qs |
| `window(L, s)` | (32 heads, max_slots) x 384 | per slot: loads S[h] once into the registers of 8 consumer warps, replays the slot's pending rows (Lazy commit, below) and writes S, then runs THE step for its own rows in order, then the gated RMS norm r = o * rsqrt(mean(o^2) + 1e-6) * norm.weight * sigmoid(z). 4 producer warps stage the rows into shared memory and do the norm. Writes S and hist for its own rows only for `kInPlace` slots |
| `commit(L, s)` | (32 heads, max_slots) x 384 | per non-in-place slot: replays rows 0..keep-1 from staging with the same step, writes S, hist <- last three of (hist, m_0..m_{keep-1}). keep = 0 is a no-op. The engine no longer uses it (lazy commit); tests and timing do |
| `chunk(L, s)` | (32 heads, max_slots) x 384, clusters of 2 | the prompt path (design A16, milestone M3): prep fused into an in-place window. Per slot, every row: conv, gates, step, r; then S and hist. Reads m, z, b, a directly; no staging, no qs |

### The step

Spec 02 step 8, S02 order: decay S' = dec S, read p = S'^T kn, delta d = (v - p) beta, write S = S' + kn d, output
o = S^T qs from the new S. f32, `--fmad=false`, every multiply-add an explicit `__fmaf_rn`. Layout: consumer warp w,
lane = 4 rg + cq holds the 4 columns j = 4Q..4Q+3 (Q = 4w + cq) for the 16 rows i = 4(8 cc + rg) + e (cc, e = 0..3), as
16 float4 registers. Summation order, part of the arithmetic (`threads_per_column()` = 8): per lane and column four
accumulators, accumulator e over its rows in ascending cc, combined (a0 + a1) + (a2 + a3); then the 8 row lanes of a
column by the tree ((x0 + x4) + (x2 + x6)) + ((x1 + x5) + (x3 + x7)), done as a reduce-scatter over lane bits 4, 3, 2
(each lane ends with one column, which it shuffles back as d to the others). The same device function serves window,
commit and chunk, so a row's bits never depend on W, k, its place in the window, the chunk cut or the other slots
(tested, below). These bits differ from the kernels before 2026-12-08 (4 lanes per column, one accumulator): the FP64
distance is the same or smaller (below); states saved by the old kernels continue with new-order bits.

## Interface (`gdn.h`)

- `Layer`: weights as stored (BF16 bits: conv1d [8192][4], A_log, dt_bias, norm.weight), product outputs m [rows][8192],
  z [rows][4096], b, a [rows][32] with row strides (b and a may share one [rows][64] buffer), `state_base` + `state_stride`,
  `stage` [rows][14,400 f32] per layer, `qs` [rows][2048] scratch (may be shared by all layers), `out` r [rows][4096],
  optional `o_debug`, the `Slot` table. Row pointers must be 16-byte aligned, strides multiples of 4.
- State per layer per slot (`kStateBytes` = 2,195,456 B; 30 layers 65,863,680 B, spec 02 5.1): S [32][128][128] f32
  in spec order [h][i][j], then hist [3][8192] f32 (raw m, newest last). Zero at the first token of a sequence.
- Staging per row per layer: 57,600 B (kn 8,192 + v 16,384 + dec/beta 256 + m 32,768). Design A9 budgets 57,472.
- `Slot {row0, nrows, state, flags, keep, nleaf, take}`: rows of a slot are consecutive window rows; `nrows = 0` =
  idle; `kInPlace` = the window commits all its rows itself (1-row slot, prompt chunk); `keep` for the commit;
  `nleaf`, `take`: the draft tree (Leaves, below). `nleaf = 0, take = 0` is the old behaviour.

## What the engine must know

- **Which Slot fields are read before `griddepcontrol.wait`.** `row0`, `nrows`, `state` (host-written mapped table,
  written before the graph launch). `flags` and `keep` are read after the wait, so a cancel latch or the accept kernel
  earlier in the same graph may write them.
- **S is loaded before `griddepcontrol.wait`** (window and commit; measured 1.5-3 us per layer faster than after the
  wait). Legal only if no kernel that writes this layer's S is in flight in the same graph launch: true for A10 rounds
  (S is written once per round, by the in-place window or by the commit, and read by nothing after that write) and for
  prompt sub-graphs that touch each layer once. A graph that runs the same layer twice must not rely on this.
- Cancelled 1-row slot (A12): set `flags = 0, keep = 0`: nothing is written. Cancelled multi-row slot: `keep = 0`.
- In-place slots shift hist from `L.m` directly (prep does not stage m for them), so `L.m` must stay unchanged until
  the layer's window kernel has run (true when the next layer's product writes it after its own wait).
- Everything is graph-capturable, allocates nothing, and every CTA executes `griddepcontrol.wait` before it exits
  (completion stays transitive along the PDL chain). One `Layer` per layer per bucket; per-round values only through
  the Slot table.
- **`chunk()` (new, beside prep + window, which still work for prompts).** One launch per layer per prompt chunk of any
  length (tested to 4,096 rows): `Slot{row0, nrows, state}` per sequence; `flags` and `keep` are ignored (every row is
  kept); `stage` and `qs` are not touched and may be null. Same S-before-wait contract as the window; hist is read by
  both CTAs of a cluster before either shifts it, so the cluster launch (attribute set inside `chunk()`) is required.
  Bit-identical to prep + window with `kInPlace` and to decoding the same tokens one by one. Needs `L.m` unchanged
  until the layer's chunk has run (as for in-place windows).
- **16-bit output (`Layer::out16`, `ld_out16`, 2026-12-08).** When set, the norm stores r rounded once (RN, `cvt.rn.bf16x2`)
  to bf16 there instead of f32 rows in `out`: the input of out_proj (K0 or K8 tiles) exactly as `prod_round_rows` made
  it, so the engine's chunk graph has no rounding pass after the scan (40 passes per chunk with qsa, 17 ms per
  4,096-row chunk) and writes half the bytes. Window and commit never set it.
- **Progress words (`Layer::done`, 2026-12-09).** Chunk mode only: the scan publishes its finished rows for a
  row-gated out_proj ("Out product behind the scan" below). Null: nothing is stored.
- `tune::` (test-only variants) is gone; the engine never used it.

## Lazy commit (2026-12-08)

The kept rows of a window are replayed by the slot's next window instead of a commit pass, so a drafted round passes
over S twice (the window reads it, replays the previous round's kept rows and writes it) instead of three times
(window read, commit read + write).
- `Layer::stage_b`: a second staging buffer. `Slot::buf` says where the window's own rows go (0: `stage`, 1:
  `stage_b`); the slot's pending rows are in the other buffer: `pkeep` rows (0: none), the first at window row `prow0`,
  the second at `prow0 + palt` (1, or for a taken leaf `nchain + take - 1`), the others at `prow0 + i`. All
  host-written, read before the wait.
- prep: a row's conv taps before the slot's first row are the last three of (hist, the pending rows' staged m): the
  history the commit would have left.
- window: the pending tiles run first, through `step<false>` (the commit's arithmetic), BEFORE `griddepcontrol.wait`:
  their inputs (the other buffer) and S come from earlier launches and no kernel of this launch touches this layer's S.
  Then S is stored (unless the slot is in place: it stores once at the end), the wait, the own rows as before. At the
  end, after the wait (prep of this launch has read hist), hist <- the last three of (hist, pending m, and for an
  in-place slot its own m). A slot with `nrows = 0, pkeep > 0` only commits: a flush entry.
- `flags` of a window slot is read before the wait now (host-written in the engine).
- Bits: the replay is the commit's step on the same staged rows in the same order, so S and hist equal the commit's
  (`kern_gdn_tests check` section 7: window pairs with every kind of pending set, in place, flush entries, a taken leaf,
  two slots).
- The engine's side (src/engine README "Lazy GDN commit"): the buffers alternate per window; slots with pending rows
  that are not in a window get a flush entry in it; a flush graph (30 windows on flush entries) before anything reads
  the state directly.

## Leaves (the draft tree, M9)

A decode slot may end with `nleaf` (<= `kMaxLeaves` = 2) leaf rows: further candidates for the position of row 1,
children of row 0, invisible to every other row. Slot rows are `[0, 1 .. nchain - 1, leaf 0, leaf 1]` with
`nchain = nrows - nleaf`.
- prep: a leaf's conv taps are (hist, row 0): it treats itself as the slot's row 1 (`pos = 1`), so its own m is
  its tap 0, row 0's m tap 1, then hist. Chain rows never see a leaf.
- window: the scan steps in the order `seq_row(i)` = row 0, the leaves, then rows 1 ..: a leaf's output comes from
  the state after row 0, through `step_leaf` (the same operations and rounding as `step<true>`, the new state in
  temporaries, so S stays the state after row 0 for the next leaf and for row 1). The producers load the rows in
  that order; norm and r go to the right rows.
- commit: `take = 0` replays rows 0 .. keep - 1 as before; `take = k > 0` (written by the accept after the wait,
  then keep = 2) replays row 0, then leaf k - 1, and shifts hist with the same mapping. So a taken leaf leaves the
  bits of decoding [row 0, leaf] one by one (tests/forward `tree_tests`: state fingerprints equal).
- `nleaf` is read before the wait (host-written), `take` after it. Chunks and in-place slots: `nleaf = 0`.

## Measured (2026-12-08, `kern_gdn_tests speed`, GPU otherwise idle)

GPU: 48 SMs at 2.55 GHz while busy, plain read 280-288 GB/s, FP32 ~119 FMA per clock and SM (packed
`fma.rn.f32x2` gives the same: sm_121 has no FFMA2, ptxas splits it). 30 layers in one CUDA graph with PDL, layer-0
weights, best of 20, per layer, three runs (before = the kernels of the morning, same test):

| N rows (1 slot) | prep + window | window alone | commit (keep N) | round | before: round (window alone) | byte model |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (in place) | 19.2 us | 19.5 | - | 19.2 us | 19.4 | 15.5 us |
| 4 | 12.4 us | 9.3 | 20.6 us | 33.0 us | 34.4 | 23.2 us |
| 8 | 15.8 us | 11.0 | 22.0 us | 37.8 us | 39.1 (13.8) | 23.2 us |
| 16 | 21.0 us | 15.1 | 25.0 us | 46.0 us | 48.9 (19.1) | 23.2 us |
| 32 | 33.4 us | 22.9 | 30.2 us | 63.5 us | - | 23.2 us |
| 4 slots x 1 | 73.5 us | 72.5 | - | 73.5 us | 72.0 | 61.9 us |
| 4 slots x 4 | 38.4 us | 34.2 | 76.2 us | 114.6 us | 120.2 | 92.8 us |

Prompt (`prompt_speed`: 4 layers, one sequence, chunk of C rows in place, best of 5-10, per token and layer):

| C | prep + window | chunk | chunk, 30 layers | before |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.83 us | 0.70-0.71 us | 21 us/token | |
| 256 | 0.81 us | 0.56 us | 17 us/token | |
| 1,024 | 0.73-0.74 us | 0.50-0.51 us | 15 us/token | ~1.0 us (30 us/token) |
| 4,096 | 0.72-0.75 us | 0.52-0.56 us | 16-17 us/token | |

Byte model: window reads S + hist (2.2 MB), in place also writes them; commit reads and writes them. For a prompt the
floor is m, z in and r out, 64 KB per token and layer = 0.23 us (7 us per token for 30 layers at 280 GB/s); design
A16's ~2 us per token is below even that.

### Why the scan is built like this (Nsight Compute, SASS)

- Each row now costs ~0.5 us (window) and ~0.33 us (commit) on top of the state traffic (was 0.65-0.75 and 0.40-0.48).
  The rest is issue-bound: per row a consumer warp issues ~373 instructions (4 FP32 ops x 64 state values, the loads of
  kn, qs, the shuffles), two consumer warps per scheduler. Measured on this GPU, FFMA issues at only 0.33-0.39 per
  clock and scheduler when its 3 operands are distinct vector registers, 0.5-0.6 with 2, 0.63-0.86 with 1 (register
  reads, not FMA units, are the limit). Four columns per thread let one kn / qs register feed four FMAs in a row; the
  decay, read, write and output passes cannot be merged without changing the arithmetic (each is 1 op per value).
- What was slow before, and the fix: (1) the q-lanes read shared memory with a lane-&3 pattern, 4 wavefronts per
  LDS.128 (now high lane bits: 2); (2) rows were staged synchronously with `__syncthreads` (long-scoreboard 21% of
  stalls): now 4 producer warps fill a double-buffered tile of 8 rows while 8 consumer warps step the previous one
  (named barriers FULL / EMPTY), and the producers also do the norm; (3) 32-long dependent FMA chains: now 4
  accumulators; (4) a rolled row loop moved the state through ~48 MOVs per row: the tile loop is unrolled.
- Chunk: the producers were the limit (consumers waited 26-35% at FULL): every `__fdiv_rn` (in each sigmoid) has a
  slow-path branch, and each branch ends a block the scheduler cannot overlap, so the 32 sigmoids of a tile ran as
  serial latency chains. Now branch-free (below) and done for all 8 rows at once: 0.81-0.98 -> 0.50-0.56 us per token.
- Not done: only 32 of the 48 SMs work (one value head per CTA; the norm needs the whole head); the q, k conv is done
  by both CTAs of a key head (could be shared through DSMEM); 8 producer warps (512 threads caps registers at 128, the
  consumers use ~127).
- The scan kernels compute the FULL / EMPTY barrier ids (`kBarFull + b`) in a register, so ptxas reserves all 16
  named barriers (`EIATTR_NUM_BARRIERS 16`; src/kern/prod README "Barriers"). That alone allows one CTA per SM, but
  384 threads x 127-168 registers (49-64 K of the SM's 64 K) allow only one anyway: constant ids would change
  nothing, so the scan kernels keep them.

### Sigmoids

`sigm_n` computes 1 / (1 + e^-x) for N values with `rcp_in_range`: MUFU.RCP and two Newton steps, the fast path of
`div.rn` with a = 1. For every float d in [1, 2^126) it equals `__fdiv_rn(1, d)` bit for bit (checked exhaustively on
this GPU, all 2^32 x: 3,257,838,673 in range, 0 differences); one branch per batch falls back to `__fdiv_rn` when any
d is outside (x < -87 or NaN). Same bits as before in prep, window, commit and chunk.

## Out product behind the scan (2026-12-09, branch pr-gdnov)

`chunk()` runs 32 CTAs (one per value head) on 32 of the 48 SMs; the engine's out_proj (K8 or BF16 tiles, 2048 x 4096)
used to start only when the whole scan had ended. Now `Layer::done` (chunk mode only, optional) makes the scan
publish its finished rows, and the engine runs out_proj behind it as a row-gated product (src/kern/prod README
"Row gate"): its first tiles run on the 16 idle SMs while the scan goes on, the rest on all 48 after it.
- The CTA of slot s and head h stores (release, gpu scope) the absolute end row of the rows whose r it has written at
  `done[32 s + h]`, every 64 rows (`kPublishRows`) and `kRowsDone` (0x40000000) after its last tile, by producer warp
  3 lane 0 after the barrier that follows every producer's norm stores. An idle slot stores `kRowsDone` at once.
- The words must be zero at the launch; the gated product zeroes them again at its end. A launch with `done` set
  must be followed by exactly one gated product reading those words (the engine's chunk graph).
- Bits unchanged (the scan's arithmetic is not touched; the product is the same tiles). `kern_gdn_tests check`
  section 6 runs its 3-slot launch (two chunks and an idle slot) with `done` set: rows and states as before, every
  word `kRowsDone`.

Measured (nsys, `forward_tests prompt speed 4096 reps=3`, stage-2 set + moe_y, base master int23 and new back to
back, medians over 90 GDN layers, per layer of 4,096 rows): scan 2,352 -> 2,601 us, out_proj after the scan's end
1,062 -> 271 us, in_proj end to out_proj end 3,347 -> 2,807 us (-16 %); per token: scan 17.2 -> 19.1 us, out_proj
on the critical path 7.8 -> 2.0 us, both 24.5 -> 20.6 us. The chunk 713 -> 692 ms (-3 %). The scan's own slowdown is
a clock step, not interference: in every new profile the first 6-9 layers of chunk 0 scan at the base's 2,320 us,
then every scan steps to 2,600-2,700 us and stays (tensor work on 16 more SMs during the scan draws more power).
Publishing every 8-row tile from producer warp 0 (each a gpu-scope release on a producer that feeds the consumers)
or every 64 rows from warp 3 made no difference. End to end: see src/engine README "GDN out_proj behind the scan".

Not done / tried: the persistent 48-CTA tile kernel behind the gate (its CTAs own fixed jobs spread over all rows,
and the 32 that find no free SM hold 2/3 of the work until the scan ends: nothing gained; one CTA per tile in
row order instead, without the cross-job cp.async pipeline (its cost not measured apart); the scan on all 48 SMs
was tried before (branch pr-gdn, "Chunk on all SMs" there: +0.5 %, within noise).

## Exactness of the prompt path (design A2, A16, section 16)

The design rejects the chunked WY / low-rank form ("breaks F4"): A16 makes the prompt path the token-serial scan, so a
token's bits do not depend on how the prompt was cut or on whether it was decoded. `chunk()` is that scan, bit-identical
(tested). The chunked form would not save arithmetic either (same multiply-adds per token); it only moves them onto
tensor cores (TF32 / BF16), which are not exact: spec 02 4.4 gives FP32 chunk-64 vs FP64 9.5e-7 against 7.0e-7 for
the recurrent form. Measured distance of this kernel's recurrence to FP64 is in Correctness below.

## Correctness (`kern_gdn_tests check`, real weights of layers 0 and 1, 96 tokens)

- Against the FP64 spec reference (`make_fixture.py`, which first reproduces the spec's test vector of 02 4.9 to
  1.9e-7), relative to the largest value: layer 0 r max 4.8e-7 / rms 3.3e-7, o 7.1e-7 / 4.4e-7, S 7.9e-7 / 7.2e-7;
  layer 1 r 3.9e-7, o 3.9e-7, S 5.3e-7; hist exact (the old order: r 5.3e-7, o 7.1e-7, S 8.9e-7). Layer 1 includes a
  head whose dec underflows to 0 in f32.
- Bit identity with single-row decoding: 322 windows per layer (W = 1..16 with every k = 0..W, W = 24 and 32 with 9 k
  each; with and without rejected rows after row k): every row's r and every state after the commit.
- A CPU twin of the step (std::fmaf in the kernel's order) on the GPU's staged rows: 65,536 o and 524,288 S values
  bit-identical.
- 5 slots in one window (keep 4, cancelled 1-row, idle, keep 9, 1-row in place) and two 40-row in-place prompt chunks
  (tile boundaries): rows and states bit-identical; idle and cancelled states untouched; padded rows not written.
- `chunk()`: 96 tokens cut into 8 chunks of 1..39 rows (state checked after each), one 96-row chunk, two slots and an
  idle one in one launch: r, o and states bit-identical to single-row decoding; unused rows not written.
- 675 checks per layer, 1,350 in all.
