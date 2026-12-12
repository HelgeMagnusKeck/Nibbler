# src/kern/qsa - full-attention block with the QSA indexer (spec 03, design A3, A11, A17, A19 stage 1)

Everything of one of the 10 full-attention layers between its input products (`q_proj`, `k_proj`, `v_proj`,
`index_qk_proj`, done by the prod family, f32) and `o_proj` (prod again): it writes u = attention x sigmoid(gate),
[rows][4096] f32. Library `fp4_kern_qsa`, header `qsa.h`, tests `tests/kern/qsa` (target `kern_qsa_tests`).

## Kernels

| Call | Grid | Does |
| --- | --- | --- |
| `prep` | rows_cap x 736 (23 warps) | q, k RMSNorm (gain 1+w, eps 1e-6) + rotation; K (rotated) and V cells as BF16 at the row's position; index queries (only rows that select); raw index key -> `rwin`; group key (mean of 4 raw keys, norm, rotation at the group's first position, f32) when the row closes a group, members from TAIL or earlier window rows of its slot; zeroes `hist` |
| `score` | 192 x 128, template R in {1,2,4,8} | per slot, rows in batches: score[g] = sum_h ReLU(iq_h . KG[g]) unscaled for every complete group; counts the top byte of each row's scores into `hist` |
| `bound` | (tile rows / 64, 96 / that) x 256 (2 CTAs per SM) | prompt tiles: per (row, group) a lower bound lb of the score from one f16 tensor-core product (proof in qsa.cu), f16 in the tile scratch; counts lb's top byte into `hist`; the row's norms (A1, A2) and the tile's largest key norms (M1, M2) into `hist` words 252-255 |
| `pick` | selecting rows x 1024 | prompt tiles: L = the budget-th largest lb (2 radix rounds, round 1 from `hist`), candidates = groups whose upper bound U(lb) = next f16 above lb x (1 + 2^-19) + W reaches L (W from A1, A2, M1, M2); those with lb > U(L) are selected whatever their scores (sure), the others' (uncertain) exact scores (8 lanes per group, the bits of `score`) and their ranks among themselves pick the rest: the selection of `select`. Over 4,096 candidates: every group exactly, then `select`'s steps |
| `select` | selecting rows x 1024 | exact radix top-k (4 byte rounds, round 1 from `hist`), ties to the lower group, output ascending in `sel`. Round 1's candidates (the scores in the threshold's top-byte bin, at most 8,192) go to shared memory and rounds 2-4 count only them; more candidates: per-warp histograms over all scores as before |
| `attend` | (rows_cap, 2 kv heads, 33 chunks) x 128, 32 KB | per chunk of 64 cells: scores x 0.0625, chunk maximum, sum, partial output (tensor cores). Dense rows of a slot in groups of 4 share one load of the cells (a warp per row); a lone row or a row that selects uses all 4 warps (split layout). One buffer holds K, then V (2 CTAs per SM) |
| `merge` | (rows_cap, 16 heads) x 256 | the chunks by the merge recurrence in ascending order, / l, x sigmoid(gate) -> `out` |
| `prompt` | prep; per tile: bound, pick; `prompt_dense` (rows/8, 2) x 256; `prompt_sel` (rows, 2) x 128 | a prompt chunk (A16) of up to 4,096 rows of one slot: the rows' u, the same bits as one row at a time. Dense rows: 8 rows per CTA share the chunk loads, merge in registers. Selecting rows: one CTA per (row, kv head), chunks in order, merge in registers, 32 KB buffer of two 16 KB halves (K dims 0-127, K dims 128-255, V cells 0-31, V cells 32-63 stream through them) |
| `commit` | (max_slots, 10 layers) x 128 | after accept: TAIL <- raw keys of positions 4 floor(n'/4)..n'-1 from `rwin`; keep = 0 is a no-op |

`forward` = prep, score, select, attend, merge (windows, up to 32 rows). `prompt` = the chunk form (below). A row's cells: all 0..T-1 while T/4 <= budget (short contexts, up to
2,051 cells), else its 512 selected groups plus the open group's T mod 4 cells (up to 2,051).

## Attention arithmetic (A3, F4: the same in every kernel and layout)

Per chunk z of 64 cells and head (tensor cores, mma m16n8k16 BF16 with f32 accumulation): S^T = K q with the cells as
M and the 8 heads of a kv head as N; q split hi = bf16(q), lo = bf16(q - hi), two accumulator chains over the 16
k-steps, s = 0.0625 (hi + lo). m_z = max over the chunk's valid cells; e = expf(s - m_z) (0 for cells past the row);
l_z = per 16-cell tile e[g] + e[g+8], xor butterfly over g (4, 8, 16), tiles added in ascending order; o_z = V^T P
with V^T by ldmatrix.trans, P split hi/lo, one chain over k-steps ascending, hi then lo. Merge, z ascending:
M' = max(M, m_z), a = expf(M - M'), b = expf(m_z - M'), l = fma(l_z, b, l a), o = fma(o_z, b, o a); u = o / l x
sigmoid(gate). Each mma output depends only on its own row and column (lab/mma), so how many rows share a load, the
layout (warp per row or split) and the prompt tiling change no bit (tested).

## Exactness (design section 3)

`--fmad=false`, every multiply-add an explicit `__fmaf_rn`, fixed reduction trees (per-lane ascending chains, xor
butterfly 16..1). Rotation angles: f32 (float)p x inv_freq (inv_freq = correctly rounded 1e7^(-i/32), table), cos/sin
in double rounded to f32. The chunk plan depends only on the row's own T. The batch template R of `score` and the
window layout do not change bits (tested: window rows, cells, group keys and TAILs bit-identical to single rows).
Chunk 64 instead of A3's 512: measured, gives 33 CTAs per (row, kv head) for parallelism at N = 1.

Prompt tiles score in two passes (`bound`, `pick`, 2026-12-09). The selection needs the exact score s only of the
groups that can make the cut: `bound` gives every group a rigorous lower bound lb <= s (q and the group key rounded
to f16, one mma; the error |D - d| <= a' B1 + a B2 from the norms of q, k and of their f16 rounding errors, PTX's
accumulation guarantee and the f32 chain's 9 roundings, all evaluated rounded up; the proof is the comment above
`bound_kernel`), and with the row's width W an upper bound U(lb) >= s. At least budget groups have s >= lb >= L, so
every selected group, and every group that ties with the last one, has U >= s >= L: the exact top budget of the
candidates, ties to the lower group, is the selection of `select` over all scores. Most candidates need no exact
score: one with lb > H = U(L) is selected whatever the scores (every group that ranks before it has U >= its s >= lb
> U(L), so its lb > L, and fewer than budget groups have lb > L). These sure ones (fewer than budget) are selected,
the rest of the selection is the top of the other candidates by s (ties to the lower group), found by ranking them
among themselves. Their exact scores use `score`'s chains and butterfly tree (8 lanes per group: levels 1-2 in a
lane, 3-5 the xor steps 4, 2, 1), so every score that is computed has the same bits. Real text (`tprompt`): 540-570
candidates per row, 58 (8K), 66 (16K), 77 (32K) and 110 (128K) of them scored exactly. Tested: lb <= s <= U for every
group of sampled rows, U < L for every non-candidate, every sure candidate with lb > U(L) and selected, the uncertain
candidates' scores bit-equal to the twin, the selections equal to single rows' (`forward`), with near-ties, exact
ties, keys in f16's subnormal range, on f16 rounding midpoints and beyond f16, and rows with more than 4,096
candidates.

## Layout and contracts

- Page (A17): 256 positions x 10 layers; per layer K [2][256][256] BF16 | V same | KG [64 groups][128] f32 =
  557,056 B; page 5,570,560 B (21,760 B per token). Page of position t: `pages[state * ld_pages + t / 256]`.
- kv8 page (`Layer::kv8`, stage-2 group kv8, A19 stage 2; section "kv8" below): per layer K8 [2][256][256] u8 | V8
  same | KE [2][256][4] i8 | VE same | KG as above = 299,008 B; page 2,990,080 B (11,680 B per token).
- TAIL per slot: [10][4][128] f32 (`kTailFloats`), entry q mod 4; written only by `commit`.
- `Slot` table (device or mapped): row0, nrows, pos0, state written by the host before the graph launch and read
  before `griddepcontrol.wait`; `keep` may come from accept in the same graph. max_slots <= 32.
- Pages must be mapped for every window position before the launch. Strides multiples of 4 floats.
- Scratch (`scratch_*`): qn, iq may be shared by all layers; `rwin` one per layer and alive until `commit`; `hist`
  [rows][256]; `part_o` 2.2 MB per row; `ld_scores` >= groups of the longest row.
- KV-only prep (`qn == nullptr`, `iq == nullptr`) appends prompt rows without output (tests fill histories this way
  in 4,094-row windows).

## kv8: int8 K and V (A19 stage 2, 2026-12-09)

Format (qsa.h). Every K and V value of a cell is an int8 code c in -127..127 times 2^e, one e (int8, -100..122) per 64
values of the cell (4 per cell and kv head): e is the smallest exponent with amax <= 127 2^e over the 64 values,
c = rint(x 2^-e) (exact scaling, RN even). Codes are stored biased (c + 128). Why this form:
- c 2^e has at most 8 significant bits, so it is exactly a bf16: the kernels decode a cell to bf16 in shared memory
  and run the unchanged arithmetic (A3, the mma chains above) on it. Every path reads the same stored bytes, written
  once by prep (window, prompt and leaf alike), so window, chunk and decode stay bit-identical (A1).
- For the same reason `Layer::kvq = 64` (prep rounds K, V to these values and stores them as BF16 cells; the
  engine's NIBBLER_KV8_EMU) gives the same logits as kv8 bit for bit: the gate measured the format through it.
- int8 rather than E4M3: a dot product's error is dominated by the largest values, where int8 keeps 7-8 bits and
  E4M3 only 4. A power-of-two scale (not an f32 scale applied after the sum) keeps the decode exact; it costs up to
  one bit of the code range. 64 values per scale (Basalt's granularity; S12: KLD +0.0016) for K's per-dimension
  magnitudes (norm gain and rotation) and V's outlier channels; 1 byte per 64 values.
- Decode: f = f32 bits 0x4B000000 | b (= 2^23 + b), x = fma(f, 2^e, -(2^23 + 128) 2^e) (exact), RN to bf16 (exact):
  per 16 values 16 PRMT + 16 FFMA + 8 F2F.
Kernels (`attend<true>`, `prompt_dense<true>`, `prompt_sel<true>`): the same shared-memory layouts and steps as BF16;
the cells come through registers (`Stage8`: 16 codes + exponent per item, loaded with ld.global.cg one step before
the buffer they go to is free, decoded into it then; cp.async cannot convert). prompt_sel streams the same four
pieces per chunk (K dims 0-127, 128-255, V cells 0-31, 32-63; 8 KB of codes each), one in flight; prompt_dense K and
V of a chunk (16 KB of codes each). The score, bound and pick kernels read the group keys (f32, unchanged) at
`layer_kg(kv8)`. Leaves: `leaf_kv` holds kv8 cells at c' = 2 r + j (qsa.h); commit copies codes and exponents.

Speed (2026-12-09, Surface N1X). Decode (`kern_qsa_tests time`, one layer, BF16 -> kv8, attend / whole layer in us):
ctx 2,048 N 1 17.0 -> 6.9 / 25.5 -> 16.3; ctx 10,000 N 1 20.7 -> 15.6 / 37.6 -> 32.7, N 8 67.8 -> 43.9 / 97.1 -> 78.1;
ctx 100,000 N 1 20.5 -> 15.0 / 95.6 -> 91.2, N 8 140.0 -> 87.4 / 237.4 -> 188.4 (ctx <= 100: +0.5-1 us). attend
reads half the bytes and gains where it is bound by them. Prompt: prompt_sel does not gain (`tprompt 32768` 14,011
-> 13,804 us per layer; nsys median per launch 11.04 -> 10.87 ms; prompt_dense 17.0 -> 15.9 us). ncu: L2 read
sectors halve (544M -> 284M), but instructions grow 1.10G -> 1.80G and shared wavefronts 338M -> 527M (the decode
and the st.shared of the decoded cells), at 255 registers and 2 CTAs x 4 warps per SM: the kernel turns from
memory/latency-bound to issue-bound and keeps its time. An L1 prefetch of the next piece (ld.ca) and a larger
carveout did not help (14,158 us); not kept. Whole read (`forward_tests prompt speed`, S vs S + kv8) is the same
within the run-to-run spread (+-5 %); decode at short context (`forward_tests speed`, position 490) +0.1 ms per
round (0.5 %).

## Leaves (the draft tree, M9)

A leaf is a slot entry of its own (`Slot{row, 1, pos0 = p + 1, keep 0, state, anchor = 1 + row0, take 0}`, entries
after the window's slots; `Layer::max_slots` counts them): one row at the position of the chain's row 1, whose only
earlier window row is its anchor (window row `anchor - 1`, the chain's row 0).
- prep writes a leaf's K, V cell and (when p + 1 closes a group) its group key into `Layer::leaf_kv`
  (`kLeafKvBytes` per layer: 32 entries of K|V and KG), never into the pages; group-key members before the leaf come
  from the anchor's row and the pool as for a chain row at p + 1.
- score and attend read the leaf's own cell and group key from `leaf_kv` (`cell_offsets` redirects position p + 1),
  every other position from the pool and TAIL as usual. So a leaf's output equals a chain row 1 holding its token.
- commit (`Commit::leaf_kv`, `pool`, `pages`, `ld_pages` new): the window slot's `take` (written by the accept: 1 +
  the window row of the taken leaf) makes TAIL position p + 1 come from that leaf's row and
  copies its K/V cell (and group key) from `leaf_kv` into the page. `take = 0`: as before.
- `Slot` gained `anchor` and `take` (zero for every non-tree use).

## Three-axis positions and the slot delta (2026-12-11, branch pr-vision; spec 16, design vision W1)

Only `prep` computes rotary angles, so it is the only kernel that changed. A row's cell (KV cell, page, group, TAIL
entry, the dense/selecting border) stays `pos0 + i`; its rotary position is new:
- `Slot::delta` (was `pad[0]`; the Slot stays 32 bytes): own position `cell + delta`, group key at
  `(cell & ~3) + delta` (a group starts at a cell; `(cell + delta) & ~3` would be wrong, and the test checks that the
  kernel does not do it). Leaves carry their slot's delta in their own entry. 0 for text.
- `Layer::pos3` / `pos3_on` (both nullptr in window graphs): `pos3` [rows][8] int32 per window row: own (t, h, w),
  the group's first cell's (t, h, w), 2 spare; `pos3_on` one device word. With the word nonzero every row of the
  launch takes its triples from the table and `delta` is ignored. Frequency i (lane i) takes axis i mod 3 (0 t,
  1 h, 2 w; mrope_section [11, 11, 10] interleaved), then the one-axis arithmetic (`rope_lane3` -> `rope_lane`), so
  t = h = w = p is position p bit for bit.
- Both are read before `griddepcontrol.wait`, like the slot table: written before the graph launch.

Tests (`kern_qsa_tests rope3`, part of `all`; BF16 and kv8): prep with the table on against a host twin of prep's
arithmetic (rope per axis, norm, rotation, group-key mean; float32 products as one rounding of the exact double
product), bit for bit: an image layout by the closed form of spec 16 3.3 (spans of 4 x 16 and 8 x 5 rows, groups
that straddle image borders; 102 of 256 rows and 26 of 64 group starts with distinct axes) and random triples up to
140,000 (128 rows from cell 5,002): q, K, iq and group keys 0 values differ. Two slots with deltas -47 and -5 in one
window (`forward`): 0 differ from the twin at `cell + delta` / group `(cell & ~3) + delta`, none equal to the twin at
`(cell + delta) & ~3`; the same window with the table holding those positions (slot deltas junk) gives every output
(qn, iq, u, rwin, sel, cells, group keys) bit for bit. A fixed window (ctx 2,060, 8 rows) and prompt chunk
(1,901..2,200, tiles of 100), with a junk table and flag 0 and with the table on at t = h = w = cell: 0 of 24.4 MB
differ from the run without a table; delta -47 by slot equals delta -47 by table. Against the build before the change
(`dump <file>` there, `cmpdump <file>` here; BF16 and kv8): no table, junk table with flag 0, t = h = w = cell: 0
bytes differ.

Speed (`tprep`: prep alone, graph of 10 layers at position 10,000, us per layer, median of 45 launches; A B B A twice
against the build before): 1 row 2.96 before / 2.87 now; 8 rows 3.32 / 3.21; 4,096 rows 718-757 before, 717-732 now
without a table and 715-734 with the table set and flag 0 (the chunk graphs' text path), one outlier run of 816 / 819
each. Equal within the run-to-run spread.

## Prompt chunks (`prompt(L, rows_cap, tile_rows, s)`, new beside `forward`)

One slot's chunk of rows_cap <= 4,096 rows (slot table as for a window: row0 0, nrows, pos0, state). Writes the
chunk's K, V cells and group keys, then u of every row. Scratch: `qn`, `iq`, `sel` ([rows][512]), `rwin`, `out` for
rows_cap rows; `scores` and `hist` for tile_rows rows only (scores and selection run tile by tile; `ld_scores` >=
groups of the chunk's last row); `part_o`, `part_ml` unused. Afterwards `commit` with keep = nrows (for all 10
layers at once, as for a window). Graph-capturable; launches 3 + 2 ceil(rows / tile_rows) kernels (per tile `bound`,
`pick`).
`Layer::out16` (optional, 2026-12-08): u rounded once (RN) to bf16 into `out16` (stride `ld_out16`) instead of f32
into `out`: the o_proj input as `prod_round_rows` made it, so the engine needs no rounding pass. `out16_h`: f16(bf16(u))
instead (an NVFP4 o_proj, engine dense_w4). Since 2026-12-09 (branch pr-fuse2) `forward()` honours it too: the window
merge writes u to `out` AND the 16-bit value to `out16` (one more 2-byte store per value), so a decode round with an
NVFP4 o_proj has no `prod_round_rows_bh` pass (7 of the 10 attention layers in the serving set: 7 kernels per round
fewer, round_bh 47 us per round at 1 request gone, the merge +~9 us). Same values as the pass (`kern_qsa_tests check`:
"forward() with out16", 32,768 values against f16(bf16(u)), u unchanged).

## Tests (`kern_qsa_tests [check|prompt|rope3|time [ctx]|tprompt [ctx [tile]]|tprep|dump <file>|cmpdump <file>|all]`, exit 1 on any mismatch)

`rope3`, `tprep`, `dump` / `cmpdump`: section "Three-axis positions" above (`all` with them: 116 checks, 2026-12-11).

Fixture `tests/kern/qsa/fixture.bin` (4.3 MB, `make_fixture.py`): real norm weights and projection bases of layers 3
and 23, spec 03 4.14 anchors. 104 checks pass. `check` (68): anchors (budget 512 and 1), contexts 1, 100, 1,000,
2,048, 2,051, 2,052, 2,060 and 9,000 with forced ties, 10,000, 100,000, two slots; per case q 2.6e-7, KG 2.7e-7,
iq 2.4e-7, u 5.7e-6 max error vs f64 (bound 1e-4); K/V within BF16; scores bit-equal to a CPU twin (4e-8 vs f64);
selection 0 off; window vs single rows 0 bits differ. Commit gets its keep from a kernel earlier in the stream
that releases its dependents at once and writes keep about 1 ms later; `commit` (PDL) reads keep only after
griddepcontrol.wait (SASS: the load follows ACQBULK; before 2026-12-08 it preceded it, a race the test did not
reproduce on this machine, so the SASS order is the proof). `prompt` (36): chunks 0..299 (tiles of 64), 1,901..2,200
(tiles of 100, across the 2,051 border), 2,047..2,058 (tiles of 5), 9,001..10,000 (128), 30,001..34,096 (4,096 rows,
256), 30,001..34,059 (4,059 rows with rows_cap 4,096, as the engine runs a chunk that ends early), and with planted
history keys for the two passes: 9,001..10,000 with near-ties (a key twice with 1-ulp noise), exact ties, keys in
f16's subnormal range and on f16 rounding midpoints (1,350-1,480 candidates per row, 1,050-1,290 of them uncertain,
37-39 ties at the cut),
30,001..30,500 with every key one key with 1-ulp noise (more than 4,096 candidates: every group exactly), 9,001..9,200
with keys beyond f16 (+-1e5) and near its top (6e4): sampled rows
(chunk, tile and 8-row edges, the border, random) against f64 and against the same row run alone with `forward` (qn,
iq, sel, out, rwin, cells, group keys: 0 bits differ); the last tile's scratch rows: lb <= s <= U(lb) for every
group, U < L for every group that is not a candidate, every sure candidate's lb > U(L) (and fewer than budget of
them, all selected), the uncertain candidates' scores bit-equal to single rows', every selected group a candidate;
TAIL after commit exact. `tprompt <ctx> [tile]`: one 4,096-row chunk ending at ctx (up to 131,072), tiles of 256 rows
by default; it also checks the bounds of every 32nd row of the last tile (layer 9) against the twin and prints the
candidates and exact scores per row (`CAND`).
`tests/forward/long` (`prompt_long_tests [reps=R] n ...`, default 4,096, 32,768, 131,072 tokens of real text): the
engine's whole prompt speed.
Timing: graphs of 10 layers; a kernel's time is the difference of the graphs of the first k and k - 1 kernels of
`forward` (graphs of one kernel alone read stale histograms and selections).

## Speed (us per layer, graph of 10 layers, best; byte model at 280 GB/s)

| ctx | N=1 before | N=1 now | model | N=8 before | N=8 now | model |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10.2 | 10.7 | 0 | 20.6 | 20.6 | 0.1 |
| 100 | 14.8 | 11.2 | 0.7 | 20.8 | 20.0 | 0.7 |
| 2,048 | 27.1 | 24.8 | 15.0 | 66.9 | 40.1 | 15.0 |
| 2,051 | 27.0 | 24.7 | 15.0 | 71.1 | 40.1 | 15.0 |
| 10,000 | 40.1 | 38.1 | 19.6 | 105.8 | 96.8 | 63.2 |
| 100,000 | 95.7 | 93.7 | 60.7 | 239.6 | 230.5 | 157.9 |

2,048, N=8: prep 3.1, score 6.7, select 0.6, attend 18.9 (was 52.5), merge 10.8. 100K, N=1: prep 2.9, score 50.1
(KG 12.8 MB), select 17.5, attend 19.5, merge 3.7.

Prompt (`tprompt`, tile 256, median of 5, us per layer; 4,096 rows ending at ctx; before = ff6ec62, same session):
4,096: 11,053 -> 8,799; 8,192: 18,110 -> 13,873; 32,768: 23,501 -> 17,520; 65,536: 35,259 -> 28,304; 131,072:
59,739 -> 44,858 (10.9 us per row). nsys at 64K (16 chunks): `score` 1.93 s -> 0.68 s (`score_prompt`: 32 rows per
CTA share each KG block, 48 group slices), `select` 0.42 -> 0.22 s (rounds 2-4 over the candidates of round 1 only),
`prep` 1,013 -> 740 us per call (rope once per row); `prompt_sel` (2.0 s, 60% of QSA) is unchanged: each selecting
row reads its own 2,051 cells (17 GB per layer at 32K, L2-bound, see Missing). One 32 KB buffer with 2 CTAs per SM
measured 17-20% faster than 64 KB with overlapped loads; the max-shared carveout another 16-20%. Whole prompt
(`prompt_long_tests`, engine, real text, ff6ec62 and now alternating, 2 runs each, tok/s): 4,096: 4,571 -> 4,676;
32,768: 4,144 -> 4,258 (best runs); 131,072: 3,682 -> 3,975.

Prompt attention, 2026-12-09 (branch pr-attn; before = b6b577c; A/B in one session, alternating):
- `prompt_sel` streams each chunk through two 16 KB halves (K dims 0-127, K dims 128-255, V cells 0-31, V cells 32-63;
  a half is refilled as soon as every warp has read it; QK k-steps 0-7 then 8-15, PV tiles ascending: same chains,
  same bits). ncu, `tprompt 32768`: 12.2 -> 11.2 ms per launch, L2 66.6 -> 73.0 % of peak; engine (`forward_tests
  prompt speed 32768`, serving stage set), a launch late in the read: 11.80 -> 10.36 ms, L2 68.7 -> 78.3 % (94.5 %
  hits).
- `score_prompt`: levels 4-5 of the tree only for the group a lane keeps (transposed, groups rotated per lane, above):
  the 4-group step 792 -> 732 instructions (32 -> 12 shuffles, 156 -> 127 FADD, 16 -> 4 FMNMX); ncu 217 -> 195 us
  per tile (32K).
- Engine, nsys of one 32K read (8 chunks, 10 layers; the machine drifts by up to 10 % between runs, so also as a
  share of all kernel time): `prompt_sel` 1,062 -> 999 ms (8.8 -> 8.2 %), 896 -> 819 ms (8.3 -> 7.4 %);
  `score_prompt` 207 -> 181 ms, 165 -> 154 ms; `select` unchanged (69 / 57 ms).
- Whole read (`forward_tests prompt speed`, serving stage set, tok/s): 32,768 tokens, 3 rounds alternating, median
  of 3 each: 4,743 / 4,526 / 4,705 -> 4,610 / 4,565 / 4,642 (the ~1 % the kernels save is inside the run-to-run noise
  of +-3 %; three earlier rounds: 4,659 / 4,496 / 4,392 -> 4,569 / 4,318 / 4,578); 131,072 tokens, one read each:
  4,236 -> 4,308 (+1.7 %).
- Tried, not kept: (a) the chunk's cell offsets one chunk ahead (the selected group two chunks ahead, the page one
  chunk ahead, stored before the K request): no gain. (b) A ring of 8 KB pieces (K dim quarters, V 16-cell tiles; one
  barrier per piece; every warp forms the e and P fragments of all 4 tiles from shared scores, no extra barrier):
  5 slots (40 KB, 2 CTAs per SM) 12.5 ms vs 11.3 (L2 65 %); 3 slots (24 KB, 3 CTAs per SM) 10.35 vs 11.33 ms under
  ncu and 9.92 vs 10.39 late in the engine, but equal in the whole graph (`tprompt`) and in the engine's nsys totals
  (827 vs 810 ms per 32K read): not worth 8 barriers per chunk. (c) `score_prompt` with 8 lanes per row and 2 groups
  per step (64 queries in registers: 125 registers, 16 warps per SM instead of 8): 19 % more instructions, issue
  stays at 63 % of the slots, 222 vs 195 us: the kernel is not latency-bound (FP32 pipes ~57 % busy, dispatch
  stalls). (d) Packed f32x2 FMAs (`__ffma2_rn`): sm_121a has no FFMA2, ptxas emits two FFMA. (e) Tensor cores for the
  scores: an mma's accumulation does not round after every product as the f32 FMA chain does, so the bits cannot be
  the same; not tried.

Prompt scores in two passes, 2026-12-09 (branch pr-attn; before = 1da153c; A/B in one session, alternating, medians):
- `tprompt <ctx>` (one 4,096-row chunk ending at ctx, us per layer): 131,072: 44,817 / 44,937 -> 36,958 / 36,531
  (-18 %); 32,768: 17,904 / 17,284 -> 15,780 / 17,445 (noisy; another session 17,031 / 16,246 -> 15,125 / 15,451).
  Two passes against one in the same binary (`tprompt <ctx> 256 0` vs a huge `two_pass_groups`): 16,384: 13,400 /
  13,244 vs 13,127 / 13,555 (equal); 24,576: 14,538 / 14,398 vs 14,980 / 14,850 (-3 %); 32,768: 15,494 / 15,445 vs
  16,503 / 16,304 (-6 %); 8,192 with two passes: 13,796 / 13,432 vs 12,684 / 12,735 before (+8 %), hence one pass
  up to 4,096 groups (16K positions).
- nsys totals of a `tprompt` run (ms): 131,072: `score_prompt` 750 + `select` 262 = 1,012 -> `bound` 259 + `pick` 266
  = 525; 32,768: 261 + 75 = 336 -> 91 + 144 = 235; 8,192: 76 + 38 = 114 -> 44 + 126 = 170 (`pick` loads each row's
  ~550 candidate keys alone from L2: the same cost per row at any context, while one pass grows with it).
  Candidates per row of real text: 541 of 2,012 groups (8K), 545 of 4,060 (16K), 553 of 8,192 (32K), 570 of 32,768
  (128K).
- Whole read (`forward_tests prompt speed`, serving stage set, tok/s): 32,768 tokens, 3 rounds: 4,766 / 4,588 / 4,508
  -> 4,593 / 4,623 / 4,517 (equal; with two passes for every row 4,494 / 4,495 / 4,253 -> 4,457 / 4,464 / 4,419);
  131,072 tokens, one read each: 4,066 -> 4,408 (+8.4 %; two passes for every row: 4,159 -> 4,439).
- The first version kept lb as u32 (f32 bits): at 128K a 256-row tile's keys (32 MB) overflowed L2: `bound` 297 +
  `pick` 401 ms, `tprompt` 39.1 ms per layer; f16 keys (16 MB) 259 + 266 ms, 36.7 ms.
- Tried, not kept: (a) smaller score tiles at long context (the old Missing item: 128 rows at 64K, 64 at 128K). The
  DRAM reads ncu showed for `select` came from ncu's cache flush (`--cache-control none`: L2 hits); one pass with
  tiles of 64 at 128K: `select` 270 -> 320-390 ms, `score_prompt` 830 -> 945-1,156 ms; two passes (u32 version)
  with tiles of 128 / 96 / 64: `bound` 308 / 392 / 439 ms, `pick` 405 / 366 / 337 ms against 297 + 401 at 256. The
  engine keeps one tile of 256 rows. (b) One thread per candidate in `pick` (a whole dot per thread, under the
  64-register cap of 1,024 threads): slower than 8 lanes per group. (c) Two 4-group steps in flight per warp in
  `pick`: slower. (d) B1, B2 per group instead of the tile's maxima (emulated on the host): 530-560 instead of
  535-575 candidates per row, not worth a second f16 per group.

Prompt scores, second round, 2026-12-09 (branch pr-attn2; before = a1b072f, one pass up to 16K; A/B alternating):
- Shared candidate loads (the first idea for short contexts) do not pay: the candidates of neighbouring rows hardly
  overlap. Union of R neighbouring rows' candidates (`tprompt`, last tile, ~545 per row): R = 2: 925 / 1,010 / 1,056,
  R = 8: 1,810 / 2,644 / 3,308, R = 32: 2,019 / 3,925 / 6,698 groups at 8K / 16K / 32K (of 2,047 / 4,095 / 8,191).
- `pick`'s time per row (globaltimer per phase, 1 CTA per SM; 8K / 32K / 128K, us): before: loads 0.8 / 0.9 / 1.7,
  gather 3.3 / 5.3 / 17.0, exact scores 9.0 / 8.8 / 12.9, radix 2.8 / 2.7 / 3.3, emit 0.9 / 0.9 / 0.7. The exact
  phase loaded ~550 x 512 B per row from L2 (~65 % of the L2 peak while it ran).
- Sure candidates (lb > U(L), above): only 58 / 66 / 77 / 110 of ~550 candidates per row (8K / 16K / 32K / 128K) get
  exact scores; exact phase 9.0 -> 1.9 (8K), 8.8 -> 2.2 (32K), 12.9 -> 4.4 us (128K). Their selection by rank among
  themselves (one pass over <= 1,024 values in shared memory) instead of 4 radix rounds: 3.0 -> 1.3 us. The candidate
  classes by two thresholds on lb (found once by a 32-ary search of warp 0) instead of U per key: gather 5.9 -> 5.2
  (32K), 19.6 -> 17.8 us (128K).
- With that two passes pay at every context where rows select: `tprompt` in one binary, two passes vs one (us per
  layer): 4,096: 8,085 / 8,145 vs 8,301 / 8,149; 8,192: 12,599 / 12,521 vs 12,800 / 12,531; 12,288: 12,678 / 12,536
  vs 13,530 / 12,945. nsys totals (ms, scoring kernels without the empty launches): 4K 43 vs 47, 8K 91 vs 118, 16K
  119 vs 200, 32K 179 vs 335. So `score_prompt` and `Layer::two_pass_groups` are gone (one launch fewer per tile; an
  empty `score_prompt` launch cost 7-23 ms per `tprompt` run).
- Against a1b072f, nsys totals of a `tprompt` run (ms): 8K `score_prompt` 76 + `pick` 31 + empty `bound` 8 = 116 ->
  `bound` 35 + `pick` 54 = 88 (-24 %); 32K `bound` 67 + `pick` 140 + empty `score_prompt` 23 = 230 -> 83 + 76 = 158
  (-31 %). `prompt_sel` (750-870 ms) is now 5x the scoring.
- Whole read (`forward_tests prompt speed`, serving stage set, tok/s, alternating; another agent's GPU jobs ran in
  between): 8,192: 5,257 / 5,277 / 5,250 / 5,218 / 5,217 -> 5,284 / 5,282 / 5,249 / 5,279 / 5,306 (median 5,250 ->
  5,282, +0.6 %); 16,384: 4,761 / 5,144 / 5,044 -> 5,212 / 5,177 / 5,194 (median +3.0 %); 32,768: 5,155 / 4,859 /
  4,847 -> 5,171 / 4,935 / 4,847 (median +1.6 %); 131,072 (one read each): 4,572 -> 4,717 (+3.2 %).
- Not done: B1, B2 per group (one huge key then widens only its own bound). U would no longer be monotone in lb:
  candidates and sure ones would need the budget-th largest U over all groups (a second radix selection per row) and
  a per-group scratch of the norms (a new buffer for the engine). Not cheap; on real text W stays small (540-570
  candidates per row at every context).


## Missing

- `pick`: per row (32K) loads 0.6, gather 5.2 (key loads 0.8, radix 2.6, classes and compaction), exact 2.2, rank
  1.6, emit 0.7 us, one 1,024-thread CTA per SM, mostly barriers and latency; two smaller CTAs per SM would overlap
  the phases but need the gather's keys in fewer registers (E doubles). At 128K the gather (17.8 us: loading the
  row's 64 KB of bounds 6.4, radix 6.0) dominates. `bound`: tensor pipe 35 % busy at 2 CTAs per SM.
- One key with a huge norm widens W for its whole tile (M1, M2 are the tile's maxima): every group becomes a
  candidate (correct, but over 4,096 candidates each row scores every group with its own key loads, slower than the
  old one pass); per-group B1, B2 would keep such a key's effect local (see the second round above).
- `prompt_sel` is at ~78 % of the L2 peak in the engine; fewer bytes need int8 KV (A19 stage 2) or shared loads for
  neighbouring rows (below).

- merge not fused into attend (needs a per-(row, head) arrival counter in scratch, a `Layer` field); merge is 10.8 us
  at N=8 (2.6 at N=1). A merge with 4x more, smaller CTAs measured no gain.
- select 17.5 us at 100K (one CTA per row, latency-bound: barrier and load-throttle stalls; dropping 3 of 4 radix
  rounds saves 3.6 us). Next: keep a row's scores in registers across the rounds, finer first histogram.
- score and select cost 3-7 us per layer even when no row selects (launch and PDL chain at N=8).
- Selected prompt rows read their own 2,051 cells (17.4 GB per layer at 32K; ncu: 70% of L2 peak, 98% L2 hits,
  tensor pipe 25%: L2-bound). Shared loads were measured on real text (raw selections of a 128K read, layer 0) and
  not built. Distinct groups of R neighbouring rows over one row's 512 (whole selection): R = 2: 1.33-1.39,
  4: 1.78-1.99, 8: 2.41-2.89, 16: 3.25-4.30 (28K .. 125K). Per 16-group chunk at the same rank (what a chunk-
  synchronous union loads): R = 8: 5.08 of 8, R = 4: 3.03 of 4 (32K): the selections differ by shifts of many
  groups, so rank-aligned unions save little. Exploiting the whole-selection overlap needs a stream in position
  order where a chunk's V stays in shared memory from its first to its last group (a row's chunk spans 28-31 union
  groups for R = 4 on average, p99 64-70, 2 KB each per kv head): a simulation with dense union scoring and a V ring
  of 32 groups (64 KB) gives 0.62-0.70 of today's bytes with 35-45% of the chunks falling back to own loads, and 1.8-
  1.9x the QK tensor work; 48 groups (96 KB) would give 0.47-0.52 but does not fit beside the K stream (99 KB per
  SM). Not worth its complexity on this GPU; int8 KV (A19 stage 2) halves these bytes directly.
- N=1 at 2K-10K still 1.6-1.9x the byte model (attend 15.7 us for 4.2 MB at 2,048); a BF16 KG would halve score bytes
  (format change).
