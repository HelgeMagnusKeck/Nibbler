# engine - the forward pass, the decode round and the Engine (design milestones M1, M2, M3, M5, M6 and M8)

`core.h` - `engine::Core`: the model loaded and placed (src/load), slot state (GDN states, KV pages, PLE rings,
TAIL, token history, DFlash 2 ring) and the round of design A10/A11 as one CUDA graph per bucket (1, 2, 4, 8, 16, 32
rows) and form (full: head, accept, commits; full + drafter block; prompt: no head, every row kept), PDL in every
kernel (F3). Per-round values (rows, tokens, slot tables, sampling, draft-commit rows) are written by the host into a
mapped control block; the round's first kernel copies it to device memory (`copy_words`) and every kernel reads that
copy. The host resets a mapped done word, launches, spins.

- `window(WindowIn[], Mode, WindowOut[])` - up to 32 slots (`kMaxWindowSlots`; 8 in M6, 16 in M8, 32 since batch-tp) and 32 rows
  in one round, at most 16 of the slots drafted (`kDraftSlotsPerCall`). `Mode::decode`: row 0 = the last
  accepted token, rows 1.. = drafts; `accept` (kernels.cu) samples t_j per row on the device, keeps drafts while
  d_{j+1} == t_j, cuts at stop tokens or the budget, writes keep into the GDN and QSA slot tables and (M5) `ring_end`
  and the DFlash slot row. The GDN window does not write S for its own rows; the slot's next window replays the
  kept rows first (lazy commit, "Lazy GDN commit" below). hc reads use
  `hc::read_window` (one call per read, up to 32 rows), PLE `gather_rows` / `mix_rows`.
- DFlash 2 (M5, src/kern/draft): every round copies the `mixed` rows of hc's attention read at layers 20, 24, 28, 32,
  36 (`tap_rows`; f16 with the NVFP4 drafter, whose fc rounds its input to f16 anyway: same bits, half the bytes)
  and runs `draft_commit` (fc + k/v into the slot's 2,064-cell ring; cells beyond `ring_end` are gated by the
  accept). `WindowIn::draft` (decode, 1 slot) selects the graph with the drafter block: after the accept,
  `draft_round` proposes 7 drafts with their walk shares q (`WindowOut::draft`, `draft_q`) for the next round.
- `prompt(slot, tokens, progress)` (M3, design A16): the prompt in chunks of up to `prompt_chunk()` (8,192) rows, one
  graph per chunk bucket (64, 256, 1,024, 4,096, 8,192): `hc::read_chunk` (writes the mixed rows already rounded as
  bf16/f16 for the next product, f32 only for drafter taps; M8), `prod_rows` (x16), `gdn::chunk`, `qsa::prompt` +
  commit (their outputs r / u go straight to bf16 rows, `Layer::out16`: no `prod_round_rows` pass since 2026-12-08), `moe_prompt` (x16 form: no `p_round`; `moe_ps.cnt` is
  zeroed once at setup), PLE gather/prod/mix rows, taps into a 2,048-row tap ring; then
  the DFlash ring commit of the last 2,047 positions (64 calls of 32 rows in graphs of 1..64 calls). States are
  bit-identical to reading the prompt token by token (F4).
- M6, several slots (design A18, opt-in by `CoreOptions`, old calls unchanged):
  - `multi_draft`: round graphs whose drafter block serves every drafted slot. Drafted slots come first in the
    window. M8: one `draft_round` call serves all drafted slots (`kDraftSlotsPerCall` = 16). The drafter-block
    graphs come in tiers of 1, 4, 8 and 16 slots (`kDraftTier`); a tier exists up to min(`slots`, 16) and a bucket
    of R rows has the tiers below R (a tier above R could never be filled); the draft scratch is sized for the
    largest tier (47.8 / ~94 / 187.7 MB for 4 / 8 / 16). The kernels' slot tables (GDN, QSA, accept) are sized for
    min(`slots`, 32) plus the leaves (never more than the 32 rows). Without `multi_draft`, more than one drafted slot is
    an error; more than 16 drafted slots in one window always are.
  - `chunk_parts`: every chunk bucket up to `kPartChunk` (4,096) also as 10 sub-graphs of 4 layers (`kChunkParts`,
    design A16 "Interleaving"). `prompt_start(slot, tokens)` + `prompt_run(parts, &read, &finished)` read a prompt
    step by step: whole chunks (parts 0, up to 8,192 rows) or a few sub-graphs of a chunk of at most 4,096 rows
    (the size is chosen when the chunk starts), with decode rounds of other slots in between. `prompt_abort`,
    `prompt_slot`, `prompt_mid_chunk`. A chunk begun in parts also ends in parts. `prompt()` is the same job run to
    the end.
  - KV pages are reference counted: `slot_pages`, `retain_pages`, `release_pages`, `page_refs`, `kv_free_pages`.
    A reset releases the slot's pages; a page goes back to the pool at 0 references.
  - Snapshots (A17), with `snapshots` entries of 74.4 MiB in mapped pinned host memory:
    - each entry holds the 30 GDN states, TAIL, the PLE ring, the DFlash ring kv + tags, pos and prev1/prev2;
    - `snapshot_save(slot, entry)` takes 0.8-1.0 ms;
    - `resume(slot, entry, history, pages, adopt)` restores the slot at the snapshot's position with the given
      history and KV pages. `adopt` takes the pages over; otherwise they are shared and the partly filled last
      page is copied (copy on write).
    - KV cells stay in place and are never copied.
- `step()` = a 1-row window; `step_debug()`, `profile()` as in M1 (profile adds the taps + ring commit family).
- Tests (`CoreOptions::test_hooks`): `save_state` / `restore_state` of one slot (drafter ring included),
  `fingerprint()` (GDN, TAIL, KV, PLE ring and the DFlash ring cells below pos), `logits_hash`, `last_experts`.

`policy.h` - design A13: `RoundCost` (T(W) prior table with and without the drafter block, plus a per-form EWMA
offset learnt from measured rounds), `DraftCalibration` (survival of a DFlash draft by its q, 16 bins, greedy and
sampled apart, prior 0.10 + 0.85 q worth 3 drafts, memory 96), `best_dflash` (d maximising E(d) / T(1 + d),
E = 1 + c_1 + c_1 c_2 + ..).

`lookup.h` - prompt-lookup drafts: the longest suffix of prompt + output seen before proposes what followed it;
`WindowPolicy` gives D and its E/T value from the match-length class acceptance and `RoundCost`.

`generate.h` - `Generator`: one request on one slot: prompt through `Core::prompt` (above 32 tokens; else 32-row
windows), then rounds: E/T of the best DFlash window and of the best lookup window, the higher one is offered; the
drafter block runs every round unless lookup offers >= 7 drafts at >= 0.8 acceptance (then the next round has no
DFlash drafts). `GenConfig::dflash`, `draft` (lookup), `prompt_chunks`.

`generate.h` (M6) also splits a round for the batch: `begin` (no GPU work; the caller reads the prompt), then per
round `propose(max_rows, cost)` (draft source, the chance of each further draft, the slot's own best count), `plan`
(the slot's `WindowIn` with the drafts the batch granted) and `finish` (takes the slot's `WindowOut`). `round()` and
`start()` are these steps for one slot, unchanged in behaviour.

`generate.h` (M8): the thinking's ends (`GenConfig::think`, a `ThinkConfig` = src/server/engine_api.h ThinkControl).
The Generator writes them itself, in the same pass, as forced rows:
- Inside the thinking a round may emit at most `think_cap()` tokens: the budget's rest and the loop limit's rest
  (`loop_tokens` minus the current run). So the device's budget cut (`DecodeParams::budget`) lands on exactly the
  token that calls for the wrap-up or the close; a cut that was only this cap is not a finish. When `after` (a forced
  call's opening) is set, `</think>` is a device stop id while inside the thinking, so the round ends right there.
- Then the ids to force (`wrap`/`close`, then `after`) wait in a queue. The next round is `[anchor, forced...]`
  (up to 31, no drafts) with `WindowIn::force_keep` = all rows (`kAcceptForced`: every row committed, nothing
  emitted by the device). The round delivers the forced ids plus the last row's own choice (`WindowOut::choice`,
  sampled as any row: the draw is keyed by position), which the host checks for stop tokens. The drafter block runs
  in that round and drafts for that choice.
- If more forced ids wait (a queue longer than the window, or the batch trimmed the slot's rows), the last row's
  choice is not delivered: the next forced id takes its place as the next anchor (it is not committed yet), and the
  round's drafts are dropped. The same replacement turns an end token inside the thinking into `close`: the end token
  is the next anchor, never committed, never delivered.
- `Round::forced` flags the engine's own ids (their info entry is empty); `Proposal::forced` is the forced row count,
  which `Batch` lowers from the last slot on when all slots together want more than 32 rows (then that slot's
  drafter block is off). Forced rows count for the KV page check.
- Result: the slot holds exactly the delivered ids (positions 0 .. len - 2, the last one is the anchor), so the
  conversation cache closes the reply as usual and the next turn resumes from its end snapshot. No cancel, no
  re-read. `forward_tests think` checks it against fresh and cached reads (bit-exact tokens and state fingerprints).
  Through the server a request that reaches a budget of 300 gives the same reply as the old second pass and saves
  a dropped round and a 320-token re-read: median 220 ms per request (src/server/README.md, measured).

`cache.h` (M6, design A17) - `ConvCache`: conversations with their token ids, KV pages (held by reference) and up to
4 snapshots (the root and the newest).
- `find` returns the conversation with the longest common token-id prefix (idle or running) and the latest
  snapshot at or before min(prefix, P-1). A running conversation also limits it to its slot's position.
- `open` resumes from that snapshot. An idle conversation the prompt continues as a whole is taken over (its pages
  move to the slot); otherwise it is forked (pages shared, the partial page copied). Without a match the slot is
  reset.
- `snapshot`, `close` (the conversation becomes idle, with a snapshot at the end of the reply), `drop`.
- `make_room(pages)`: LRU eviction of idle conversations when the KV pool or the snapshot pool runs out.
- Exact by F4: a resumed slot holds the bits of a fresh read (the cache identity test).

`batch.h` (M6, design A18/D8) - `Batch`: several requests on the core's slots; one thread calls `add` and `step`.
- Requests beyond the slots wait in an unbounded queue.
- Prompt reads run one slot at a time. The prompt is matched against the cache; snapshot points are the end of
  the first turn (if >= 256 tokens in) and the last `<|im_start|>` before P-1; points closer than 16 tokens are
  skipped. Pieces up to 32 tokens go through windows, longer ones through the chunk path.
- While other slots decode, the batch alternates one decode round with one prompt slice. A slice is one 4-layer
  sub-graph by default (`prompt_slice_ms` 0, `interleave_chunk` 0, see Measured); with no decoder, whole chunks
  run.
- Every decode round puts all decoding slots into one window, drafted slots first. Each slot proposes its own
  drafts; the joint rule of A13 (add the row with the largest chance c while c * T(R) >= E * (T(R+1) - T(R)), 32
  rows in all) shares the rows out, with T from the batch's own `RoundCost` of multi-slot rounds. M8:
  `BatchConfig::slot_costs` (default on) gives that `RoundCost` the slot count of the round, so T is the measured
  table T(n, R) of rounds with n slots (policy.h) times one learnt factor.
- M8: `BatchConfig::whole_prompt_max` (default 256): a chunk-path prompt piece of at most this many tokens is read
  as one whole chunk graph even while others decode (one ~40-100 ms round instead of 10 sub-graphs between decode
  rounds). Longer pieces are still read in sub-graphs.
- KV pages are checked before every round (idle conversations make room; a full pool ends the newest request).
- `cancelled()` is polled before every step: a queued request leaves, a running one completes as cancelled, its
  conversation is kept up to its last consistent point.
- `view(slot)` gives the dashboard values.

`engine.cpp` - `fp4::Engine` (src/server/engine_api.h) on `Batch` + `ConvCache`.
- Up to 32 slots (`Settings::slots`, clamped to `kMaxWindowSlots`). The server's default is 8 (`--slots`).
- KV pool (the conversation cache): `Settings::kv_gib` (`--kv-gib`), 0 by default = auto (2026-12-10, branch
  pr-kvauto; core.cpp `kKvAuto*`): 4 GiB plus the free GPU share above the block and a 6 GiB reserve, at most
  16 GiB. 4 GiB holds 197,376 BF16 tokens (kv8: 367,616) for all conversations together, 16 GiB 789,504. A 32 GiB
  share keeps 4 GiB; the 64 GiB share gets 16 (device block 40.7 GiB, 44.6 of 64 GB in use). When even 4 GiB does
  not fit, the pool gives way down to 1 GiB (`kKvAutoFloorGiB`), keeping 1 GiB of headroom for the driver
  (`kKvAutoHeadroomGiB`; 2026-12-11, branch pr-vision): the vision tower and its picture cache (1.6 GiB) are
  allocated before the engine, and a 32 GiB share then gets 3.75 GiB (185,088 tokens).
  Why: idle conversations stay in the pool until it is full (LRU). With 4 GiB, five conversations of 47K tokens one
  after the other pushed the first one out: its next turn read 46,827 tokens again (8,478 ms to the first token);
  with 16 GiB it resumed from the cache (54 ms). Writing speed is the same (new code C++, 3 runs each, 4 GiB
  222.6-223.3 tok/s, auto 221.6-227.2).
- Snapshot entries: auto (`CoreOptions::snapshots` -1): 32, or 64 when an auto pool grew and the free RAM has room
  (64 x 74.4 MiB = 4.65 GiB pinned). `NIBBLER_SNAPSHOTS` (0..4096) overrides this; 0 turns the cache off.
- `chunk_parts` and `multi_draft` are on when slots > 1.
- Any number of requests is accepted (the server's own connection limit, 128, applies); `Finish::cached_tokens` is
  filled.
- `think_control()` is true (M8): `RequestSpec::think` goes to `GenConfig::think`; the engine's own ids reach the
  Sink with `TokenInfo{}` (logprob 0, no alternatives) and count in `predicted_n`. `NIBBLER_THINK_CONTROL=0`
  (measurement only) reports false, so the server ends the thinking with its second pass as before M8.
- `NIBBLER_TRACE=<file>` (measurement, off by default): one line per launch-thread iteration (rows, tokens, and in
  us: between iterations, taking new requests, `Batch::step`, the round's graph launch and spin wait, the
  `Sink::tokens` calls, the status publish), appended whenever the batch falls idle. Measured 2026-12-08 (build
  srv, through `tests/server/stream_speed.py`): the spin wait is 99.9 % of a decode round; everything else on the
  launch thread is 10 us per round at the median with one request (Sink 1.9 us, publish 0.3 us) and 22 us with four
  (Sink 5.5 us); the lock between iterations never waits (max 7 us). The launch thread never waits for the server.
  M8: a `# request prompt P cached C read R generated G rounds N prompt_ms .. decode_ms .. finish F` line per
  finished request, in order with the rows (`tests/server/think_real.py measure` reads it).

(Before M6, `engine.cpp` ran on the Generator.) `run.cpp` - `nibbler-run.exe`: as M1 plus
`--no-draft`, `--no-dflash`, `--no-lookup`, `--no-chunks`, `--max-window W`. Since 2026-12-10 it runs the server's
precision set (kStageServe) unless NIBBLER_STAGE2 / NIBBLER_STAGE choose another (before: kStageDefault, the head
only), and `--profile` also measures the plain read rate of the weights' memory (the best 1 GiB read at 8 places)
and prints the pass's share of it.

Model files: `CoreOptions::model_dir`, `drafter_dir` and `w4_file` (the dense_w4 side file) default to this machine's
folders (src/model/paths.h `kDev*`); `Settings` (engine_api.h) carries all three from nibbler.exe into them (an empty
one keeps the default). nibbler.exe and nibbler-run.exe take `--models <root>` (`<root>\qwen4-nvfp4`,
`<root>\dflash2`, `<root>\w4\dense-nvfp4.safetensors`; default `<exe dir>\..\models` when it exists) and
`--model-dir`, `--drafter-dir`, `--w4-file` for single paths, and check that the files are there before the engine
opens (src/server/README.md "nibbler"). `NIBBLER_W4_FILE` still overrides `w4_file`. At open, after the load plan and
before the first allocation, `check_ram` compares the pinned host memory the start takes (the plan's mapped regions,
the snapshot pool, the read ring, the token history: ~22.9 GiB with the server's settings) with the free RAM
(`GlobalMemoryStatusEx` `ullAvailPhys`) and stops with a plain message when it does not fit.

## Where the engine stands (2026-12-10, master 114d7d9)

The user's speed test (LlamaServer `speed-test.ps1 -Port 8085`, seed 42, server defaults: 192K context, 8 slots,
the serving stage set with `dense_w4`, head approx 128, `prompt_k8` with `prompt_k8_min` 4,096):

| Test | C++ | C# | JS |
| --- | ---: | ---: | ---: |
| New code | 232.0 | 256.5 | 254.4 |
| Rewrite a file | 831.9 | 519.9 | 558.9 |
| Edit a file | 543.9 | 519.5 | 530.3 |
| Write tests | 236.0 | 298.5 | 310.5 |
| Think, then code | 184.8 | 184.3 | 190.7 |

- The 15 writing tests: 272.0 tok/s (all tokens over their writing time).
- Reading 4K / 32K / 128K tokens: 6,070 / 6,232 / 5,826 tok/s, with peaks of 6,071 / 6,466 / 6,476.
- 1 / 2 / 4 / 8 requests at once: 256 / 344 / 451 / 589 tok/s in total.
- New code, traced (`NIBBLER_TRACE`, 9 texts, 2026-12-10): 228.8 tok/s, 4.105 tokens per round, about 18.2 ms per
  round.

The sections below are the dated measurements of each step that led here; their numbers are those of their own
build and day.

## Draft source choice (2026-12-09, branch pr-accept)

One request: each round the Generator offers the source with the higher E / T (DFlash: at most 7 drafts in 8 rows;
lookup: up to 31 drafts in 32 rows, the drafter block skipped when lookup offers >= 7 drafts at >= 0.8). Two cold
starts kept a verbatim copy on DFlash rounds of 8 tokens, although lookup windows keep 31 drafts at once:

- `RoundCost` learns one offset per form (with / without the drafter block) from the rounds it sees, and the
  Generator's RoundCost starts fresh with every request. The prior table is an older build's (20.4 ms for one row;
  int35 runs 11.3 ms with the drafter block, 8.5 ms without), so the form without the drafter block, never run yet,
  was costed 8-12 ms too slow: T(32 rows) 41.3 ms instead of about 29. Now a form not seen yet takes the other form's
  learnt offset (policy.cpp `RoundCost::ms`, one slot only; the Batch's multi-slot scales live across requests).
- Lookup's prior acceptance for matches of 16+ tokens was 0.90. With it, E(31 drafts) is 9.7 tokens in about 29 ms,
  less than a DFlash round that keeps all 7 (8 tokens in about 18 ms); so the long window was never tried and the
  class never learnt that a copy keeps nearly every draft. The prior is now 0.95 (lookup.cpp `kPrior`): a wrong try
  costs one round, after which the class has learnt from it.

Before, the switch to lookup came by chance (a round whose DFlash q fell): copy/01 ran 38 rounds in `drafted m5` and
20 in `drafted copy`. Tokens are unchanged (A14: drafts never change the output).

Measured, A B B A (base = master 3bee798 build int35, fix = this branch; 15 s pauses; GPU 52-68 C at 2,340-2,359 MHz;
tok/s with drafting on, the two runs of each arm; `NIBBLER_STAGE2` = the full list):

| probe | base tok/round | fix tok/round | base tok/s | fix tok/s |
| --- | ---: | ---: | --- | --- |
| `drafted copy copy2`: copy/01 | 22.00 | 25.88 | 759 / 701 | 843 / 851 |
| copy/03 (Python) | 12.24 | 24.47 | 405 / 455 | 743 / 741 |
| copy/02 (German) | 22.62 | 24.13 | 708 / 755 | 822 / 809 |
| copy/04 (C++) | 8.42 | 25.25 | 325 / 352 | 772 / 772 |
| copy total | | | 483 / 512 | 793 / 791 (+59 %) |
| `drafted m5`: chat/03 (new code) | 4.57 | 4.74 | 234 / 262 | 271 / 264 |
| chat/01 (prose) | 1.82 | 1.82 | 110 / 131 | 131 / 107 (same rounds) |
| copy/01 | 11.58 | 25.88 | 580 / 589 | 987 / 973 |
| `think_probe 1 gen 768 0` (greedy think) | 2.81 | 2.81-2.82 | 185.3 / 187.5 | 186.1 / 187.8 |
| `think_probe 0 gen 768`, rs, T 1 | 2.69 | 2.69 | 169.6 / 170.8 | 170.9 / 170.7 |
| `batch_probe speed 1 tokens=384` (greedy code) | 3.15 | 3.20 / 3.25 | 203.0 / 204.2 | 188.5 / 196.8 |

New code and thinking never had a 16+ match here, so they run the same rounds (think: 273 / 285 rounds in all runs).
`batch_probe` is the one exception in the table: its fix runs had slower rounds (17.0 / 16.6 ms against 15.5 / 15.4,
the chip shared with another agent's job), and the drafts the policy picks follow the measured times; a rerun of
both builds alone gave the same 122 rounds and 3.15 tokens per round (204.8 / 205.0 tok/s), no lookup round taken.

Also re-checked here, no default changed (same session):
- `NIBBLER_TREE=2` (both leaves in every DFlash round) for greedy: more tokens per round (`batch_probe speed 1`
  3.15 -> 3.62-3.66, think 2.81 -> 3.04) but 7.4 instead of 5.0 rows and +2-4 ms per round; tok/s 190.4 / 208.2
  against 203.2 / 204.4, think 167.3 / 179.0 against 183.6 / 186.1, chat/03 241 / 250 against 263 / 263. Only 5 %
  of the greedy think rounds took a leaf. Policy 1 (leaves for sampled only) stays.
- Hot vocabulary (`draft_probe` chat/01-10 + copy/02, 128 tokens, pooled loop AL; `kern_draft_tests hot N`,
  candidates + walk, 1 slot): 96K AL 3.075, 436 us; 128K 3.151, 578-589 us; 160K 3.160, 727 us; full 3.170, about
  1,080 us. Against 128K: 96K -2.4 % AL for -0.15 ms per round (about -1.5 % tok/s), 160K +0.3 % for +0.14 ms
  (about -0.6 %), full +0.6 % for +0.5 ms (about -2.4 %). 131072 stays.

## Draft tree (M9)

A DFlash round may add up to two leaves: the drafter selector's second and third candidate for the first draft
(`WindowOut::alt`, src/kern/draft README "Alternatives"), as further rows for position p + 1 beside d1.
- Interface (all compatible, defaults keep the old behaviour): `WindowIn::leaves` (0..2 ids, decode mode, >= 2
  chain rows, no `force_keep`; distinct and != tokens[1]); `WindowOut::alt`, `alt_q`, `taken` (1 + the leaf kept, 0
  = none); `Core::leaf_capacity()` (leaves per window: min(2 x window slots, 16)); `GenConfig::tree` (-1: from
  `NIBBLER_TREE`, default 1; 0 off, 1 the policy, 2 every drafted round with both leaves, for tests);
  `Proposal::leaves`, `leaf_chance`, `leaves_always`; `plan(p, drafts, leaves = -1)`; `Round::leaves`, `taken`.
- Window layout: a slot's rows are `[anchor, d1 .. dd, leaf 0, leaf 1]`; a leaf sees only the anchor and the
  history (GDN: src/kern/gdn "Leaves"; QSA: src/kern/qsa "Leaves"; PLE: a spare ring per leaf, `opt.slots + k`,
  filled with the slot's tap rows by `leaf_ring` before layer 0 and copied back for a taken leaf after the accept;
  DFlash ring: the commit row of a row not kept gets position INT_MAX, so only kept rows are written).
- Accept (A14, kernels.cu): row 0 draws t0 as always (same Philox key). If t0 == d1 the chain goes on as before;
  else if t0 equals a leaf, that leaf's row draws t1 (key: position p + 2, as a chain row 1 would) and the round
  keeps 2 rows (`take` into the GDN and QSA slot tables); else 1 row. So the tokens are those of undrafted decoding,
  sampled or greedy; the next drafter anchor is the leaf's choice.
- Policy (policy.h `AltCalibration`, `best_tree`): P(t0 == alternative k) per share bin (16 bins, prior 0.8 x
  share), learnt from every DFlash round. Per round the best (drafts, leaves) by E / T(1 + d + l), with E = 1 +
  sum of the chain's chances + the leaves' chances. The batch's joint rule treats a leaf as one more row with its
  chance (only with >= 1 draft, within `leaf_capacity()`).
- Measured (2026-12-08, this Surface, through tools\gpu.ps1, median of 2 interleaved runs; base = the commit before,
  tree 0 / 1 = this build with `NIBBLER_TREE` 0 / 1). `think_probe <p> gen 1500` (the speed test's three think
  prompts, T 1, top-p 0.95, top-k 20, seed 42), tok/s and tokens per round:

  | stage 2 | prompt | base | tree 0 | tree 1 | tokens/round base -> tree 1 |
  | --- | --- | --- | --- | --- | --- |
  | head | 0 (C++) | 100.4 | 100.0 | 105.2 (+4.8 %) | 2.46 -> 2.66 |
  | head | 1 (C#) | 99.4 | 99.2 | 102.9 (+3.5 %) | 2.46 -> 2.61 |
  | head | 2 (JS) | 106.4 | 106.5 | 111.5 (+4.8 %) | 2.66 -> 2.87 |
  | gdn,hc,head | 0 | 114.9 | 114.6 | 117.2 (+2.0 %) | 2.25 -> 2.44 |
  | gdn,hc,head | 1 | 117.2 | 116.6 | 120.3 (+2.6 %) | 2.29 -> 2.48 |
  | gdn,hc,head | 2 | 111.2 | 111.0 | 116.2 (+4.5 %) | 2.22 -> 2.45 |

  About one leaf per round, 13-17 % of them taken. `forward_tests drafted m5` (greedy): head 213.6 -> 222.2 tok/s
  (+4 %, prose x1.31 -> x1.45); gdn,hc,head 323.2 -> 316.3 (-2 %: on new code the leaves are almost never taken). So policy 1 adds leaves only to sampled requests;
  greedy requests get leaves only with tree 2.
  The tree's fixed cost (tree 0 against base: the PLE ring kernel, QSA entries for leaves) is 0.3-0.5 %. Chains
  from the second candidate did not pay in the trace replay (`tree_sim`), so leaves have no children.

## Speculative sampling (server default for sampled requests, design A14 "rs" / spec 11 I8)

Since 2026-12-08 the server (engine.cpp) runs sampled requests with rs: about +7 % in think mode over four seeds,
+10 % at T 0.7; the price is that a seed no longer repeats the text. `NIBBLER_SPEC=match` on the server brings
back seed-exact output. Tests and probes keep `GenConfig::spec = -1` (match unless NIBBLER_SPEC says rs).

Sampled requests may accept their DFlash drafts by the speculative-sampling rule (Leviathan et al., Chen et al.)
instead of sample-and-match. `GenConfig::spec` (-1: `NIBBLER_SPEC` = `match` | `rs`, default match; 0 match; 1 rs).
Greedy requests are the same in both modes (the flags are ignored for them, `spec_tests stat`).

- **Drafts drawn from q.** With `WindowIn::spec & kSpecDraw` the drafter's walk (src/kern/draft README "Sampled
  drafts") draws each draft instead of taking the first maximum: q_e = the request's sampler (temperature, top-k,
  top-p, min-p; no penalties) on the 16 selector scores of row e given the drawn predecessor (the lattice row of
  d_{e-1}), renormalised over the candidates it keeps. It writes, per ring, a `DraftQ`: the anchor position, the
  drafts, and per row the 16 candidate ids with their exact f32 q.
- **Valid although DFlash drafts the block in parallel.** The proposal of a draft only has to be a distribution
  that is fixed before the draft is drawn and depends on nothing but the context and the drafts before it. The
  block's hidden rows depend only on the anchor and the committed context; the candidates and the lattice rows are
  functions of them; q_e is a function of them and of d_{e-1}. So q_e is a function of the accepted prefix (with the
  head-values form, `NIBBLER_SPEC_Q=head`, not even of d_{e-1}); the rule needs nothing more. A q restricted to the
  16 screened candidates is fine: it is renormalised, and the residual is taken over the full p.
- **The accept** (kernels.cu, `AcceptSlot::spec` = `kSpecRs`, set by `kSpecAccept`): row j with draft d = d_{j+1}
  computes p_j as always (penalties, temperature, top-k, top-p, min-p over the head's top-20), keeps d when
  u1 * q_j(d) < p_j(d) (probability min(1, p/q)), else draws from norm(max(0, p_j - q_j)) over p_j's kept candidates
  and the round ends there; the last row draws from p as always. Every token is then distributed exactly as an
  undrafted draw, but it is no longer the same token as the undrafted stream with the same seed.
- **Random numbers**, all Philox4x32-10 keyed by the request's seed, counter (position of the token, stream, anchor
  position, 0): stream 0 the target's own draw (counter (P, 0, 0, 0), as before), 1 the accept test, 2 the residual
  draw, 3 the drafter's draw (src/gpu/philox.cuh). Nothing is carried between rounds, a cancelled round needs no
  state. The anchor position in the counter gives every drafter block fresh draws for positions an earlier block
  also drafted.
- **Which drafts may be offered.** The rule is exact only if the decision to offer draft j does not depend on d_j
  itself (a policy that offered a draft only when it was the likely one would bias the output towards it). So in rs
  mode the walk's share output q is the row's largest share (a function of d_1..d_{j-1}, not of d_j), the number of
  drafts is a stopping rule (policy.h `stop_dflash`: draft j is offered when, with q_1..q_j known and later chances
  extrapolated, a window that includes it beats stopping before it), and the choice between DFlash and lookup drafts
  uses q_1 alone. The batch's joint rule adds a slot's rows in order of their chances, up to that count.
- **Lookup drafts** keep the match rule (they are not drawn from a q); a round uses one source per slot.
- **Tree (rs-tune):** on in rs mode, as in match mode (`GenConfig::tree`). The sampled walk writes as leaves the two
  best candidates of row 0 other than the drawn d_1 (src/kern/draft README "Sampled drafts"). The accept keeps the
  rule for the chain; when d_1 is refused, the residual draw t_0 takes a leaf whose id it is, and that leaf's row
  draws t_1 (stream 0 at position p + 2, as a chain row 1 would; only one of the two rows is ever used). This is the
  recursive rejection sampling of SpecInfer with point-mass proposals for the leaves: a leaf y offered after d_1 was
  refused is kept with probability r(y) (r = the residual), else r without y goes on; that gives the same token as one
  draw from r, so taking a leaf by matching the residual draw is that rule, and it changes no distribution. Hence the
  leaves may depend on d_1 (they are chosen after it), and their number may depend on anything but the residual draw:
  after `stop_dflash`, `best_leaves` (policy.h) adds the leaves that raise E / T. The leaf chances are learnt only
  from rounds that offered d_1 (there t_0 is a leaf only after d_1 was refused). The leaves stay out of the value that
  chooses between DFlash and lookup drafts (that choice must not depend on d_1). Measured on 3,300 recorded rows
  (`think_probe rsdump`, row 0): P(t_0 = leaf 1) 0.090 / 0.097 (T 1 / T 0.7), leaf 2 0.040 / 0.044, against 0.115 /
  0.106 and 0.061 / 0.054 for match's leaves; together with d_1: 0.80 / 0.83 per first position against match 0.76 /
  0.82. `spec_tests stat` checks the leaf rows' tokens against their p and that a leaf is taken exactly when drawn.
- **Repeatability:** the output of rs mode depends on the round boundaries, which the window rule takes from
  measured round times; two runs of one seeded request can differ (each one is a correct sample). A fixed schedule is
  repeatable (all draws are counter-based).
- Safety net: a row whose `DraftQ` does not match the window (other anchor position or draft id) falls back to the
  match rule for that row.
- **q's temperature (rs-tune):** 0.8 x the request's by default (`NIBBLER_SPEC_QT=x` overrides). Measured offline on
  recorded rows (`think_probe <p> rsdump`: every round offers all 7 drafts drawn from q and dumps per row the 16
  scores and the target's top-20; 1,755 rounds at T 1, 1,548 at T 0.7, three prompts): sum min(p, q) at row 0 is
  0.665 / 0.671 / 0.669 / 0.642 (T 1; q temperature factor 1.0 / 0.8 / 0.9 / 1.25) and 0.681 / 0.683 / 0.683 / 0.670
  (T 0.7), the expected tokens of a 7-draft round 2.54 / 2.58 / 2.56 / 2.44 and 2.82 / 2.83 / 2.83 / 2.76; 0.8 is
  best or tied in every row and at both temperatures, but the gain is about 1 %. A mix with the point mass on the
  best candidate or a q by rank only are worse. The ceiling is the drafter: p's mass on the 16 candidates is 0.92 at
  row 0 but sum min(p, q) 0.67, because q is sure of a wrong first candidate (row 0: q's largest share 0.69 on
  average, p of that candidate 0.56). For comparison, p(the greedy walk's draft) is 0.588 / 0.659.
- **The draft count (rs-tune, not changed):** a replay of the recorded rounds (`a_j = min(1, p_j(d_j) / q_j(d_j))`,
  the round time from `RoundCost::prior` minus 6 ms; tokens per ms x 1000 at T 1 / T 0.7) puts `stop_dflash` on the
  largest share at 122.0 / 136.1 (the best fixed count, 4 drafts: 116.6 / 126.7); a rule that knew sum min(p_j, q_j)
  before the draw would reach 127.3 / 144.5. No feature known before d_j closes that gap: calibration bins by depth x
  share, the previous draft's own share (allowed: offering d_j may depend on d_{j-1}), the second share, or a renewal
  threshold (offer while the marginal tokens exceed the long-run tokens per ms instead of the round's E / T) all land
  within 121.7-122.1 / 135.6-136.4; a least-squares fit of the survival on these and the entropy explains 24 % of its
  variance against 46 % for sum min(p, q).
- Knobs for measurement: `NIBBLER_SPEC_Q=head` (q from the head values of the row alone, no lattice),
  `NIBBLER_SPEC_QT=x` (q's temperature = x times the request's, default 0.8), `NIBBLER_TREE=0` (no leaves).
- Tests: `spec_tests stat|draw|engine` (tests/forward/spec_tests.cpp; stat also runs leaves, a stopping rule on
  d_{j-1}, and as a control a rule that looks at d_j, which it must catch); `forward_tests drafted sampled` prints but
  does not compare sampled output under `NIBBLER_SPEC=rs`.

Measured (2026-12-08, this Surface, through tools\gpu.ps1, NIBBLER_STAGE2=gdn,hc,head,attn_q,attn_k,attn_o,shared).
Before rs-tune (master 11296a2: q at the request's temperature, no leaves), seed 42, 3 rounds: rs against match
+12 % / +5 % / -3 % on the three think prompts, -2 % at T 0.7. rs-tune (leaves, q at 0.8 x T), interleaved base /
rs, 3 rounds, median; base = master 11296a2 (match), rs = this build with `NIBBLER_SPEC=rs`. `think_probe <p> gen
1500` (T 1, top-p 0.95, top-k 20, seed 42) and `forward_tests drafted sampled` (T 0.7, 96 tokens, chat/03 + chat/07,
total tok/s with drafting on):

| test | base tok/s | rs tok/s | rounds base / rs | tokens/round base -> rs | drafts kept base -> rs |
| --- | --- | --- | --- | --- | --- |
| prompt 0 (C++) | 128.3 | 138.3 (+8 %) | 128.3 120.7 128.5 / 138.3 146.9 115.8 | 2.50 -> 2.98 | 48.9 % -> 47.5 % |
| prompt 1 (C#) | 137.0 | 128.1 (-6 %) | 133.2 137.0 139.8 / 124.6 128.3 128.1 | 2.76 -> 2.55 | 51.3 % -> 40.9 % |
| prompt 2 (JS) | 137.9 | 137.8 (0 %) | 135.1 137.9 137.9 / 130.1 138.0 137.8 | 2.69 -> 2.72 | 50.7 % -> 46.1 % |
| drafted sampled (T 0.7) | 111.6 | 123.2 (+10 %) | 111.6 109.0 112.2 / 123.2 123.2 123.0 | 2.67 -> 3.07 | 46.7 % -> 44.6 % |

The rs text changes with the round schedule, and the speed with the text: seed 42's prompt 1 gives rs a hard text
(2.44-2.55 tokens per round in every run; before rs-tune its text there gave 145 tok/s), so one seed says
little. Seeds 1-4 (`THINK_SEED`, one run per seed, prompt and arm, interleaved; all arms this build; pooled = sum
tokens / sum ms over the 4 runs): match 127.1 / 123.2 / 128.3 tok/s on prompts 0 / 1 / 2, rs 145.4 / 130.9 / 129.7
(+14 % / +6 % / +1 %); all three prompts together 126.2 against 135.0 (+7 %), the think phase alone 122.6 against
133.1 (+9 %; 2.45 -> 2.77 tokens per round, drafts kept 46.4 % -> 43.9 %, drafts per round 3.12 -> 4.03). The
parts, same seeds: rs before rs-tune (q at T, no leaves) 128.1, q at 0.8 x T without leaves 130.9, leaves with q at
T 132.0, both 135.0. rs offers more drafts (about 2,100-2,250 against 1,850-1,950 per 1,500 tokens) and keeps a
smaller share. Default: match (rs is ahead on average and at T 0.7, but not on every text: up to -6 % on one
prompt at one seed; and it gives up repeatable seeded output).

## Stage 2 and score mode (M7, design A6 / A7)

- `CoreOptions::stage2` (-1 = from the environment) selects stage-2 groups, each on or off (`kStage*` in core.h):
  - `kStageGdn`: GDN in_proj [a; b; qkv; z] (fused) and out_proj as K8 (int8 rows + f32 row scale, src/kern/prod k8.h);
  - `kStageAttn` = `kStageAttnQ | kStageAttnK | kStageAttnV | kStageAttnO` (M9: four bits, gated one by one): QSA
    q_proj, k_proj, v_proj, o_proj as K8, each on its own (the indexer stays BF16); o_proj only in the attention
    layers 3, 7, 23, 27, 31, 35, 39 (`kAttnOLayers` in core.cpp; 11, 15, 19 stay BF16, tests/gate/README.md M9);
  - `kStageHc`: the 81 hyper-connection modules' down, up, inject as E4M3 + 2^x per 32 (src/kern/hc e4m3.cu);
  - `kStageHead`: lm_head as two int16 planes with the screened pass (src/kern/head head2.h);
  - `kStageShared` (M9): the shared expert's gate+up and down as K8 in layers 0..19 (`kSharedLayers`; src/kern/moe
    README "Shared expert as K8"); its gate vector stays BF16;
  - `kStageMoeY` (2026-12-09): the routed experts' outputs y stored as f16 between the down product and the
    combine, all 40 layers, decode and prompt alike (`MoeLayer::yfmt`; src/kern/moe README "y as f16");
  - `kStageKv8` (2026-12-09, A19 stage 2; passes the gate, tests/gate README "kv8"; not in `kStageServe`): the KV pages of the 10 attention layers as int8 codes
    times a power-of-two scale per 64 values (src/kern/qsa README "kv8"; `Layer::kv8`, `Commit::kv8`): 11,680 instead
    of 21,760 B per token, so the same `kv_gib` holds 1.86x the tokens (the start-up line prints the format, the pages
    and the tokens). The format is fixed per start: pages, the resume copy (`page_b`), the fingerprint (codes and
    exponents) and the leaves follow it. The gate's stage-1 runs (NIBBLER_GATE_NULL / FAKEQ) drop it before the pool
    is sized. `NIBBLER_KV8_EMU=<group>` (tests/gate, BF16 pages only): prep rounds K and V to kv8's values with that
    group size (8..256); with 64 the cells hold exactly the values kv8 decodes to, so the logits equal kv8's bit for bit.
  - `kStageMoeA8` (2026-12-09, in `kStageServe` since int28): the routed experts on the 8-bit tensor rate, all 40 layers,
    decode and prompt alike (`MoeLayer::a8 = 2`; src/kern/moe README "W4A8"). Default form H4: gate+up W4A8 (x as
    MXFP8, the NVFP4 weights transcoded to E4M3 per 32 values), h as int8 with a power of two per 32, down weights
    transcoded to int8 likewise, s8 x s8 (inside the quality budget). `NIBBLER_MOE_A8=gu`: form E2 (h f16, down on
    A16); `=full`: form E1 (h MXFP8, down W4A8; over the budget, for comparison). Speed: see the moe README.
  - `kStageDenseW4` (2026-12-09, in `kStageServe` since branch pr-w4def): the dense matrices as NVFP4 (E2M1 codes, an
    E4M3 scale per 16 values, one f32 scale per matrix; run by K3 on f16 rows, so `dense_a8` does not apply to them;
    src/kern/prod README "W4"). Values from our own GPTQ side file, `CoreOptions::w4_file`: `<models>\w4\dense-nvfp4.safetensors`
    or `--w4-file`, by default `<models>\w4-own-20261209-full\dense-nvfp4.safetensors`
    (src/model/paths.h `kDevW4File`, every dense_w4 matrix: 150, nothing by RTN), SHA-256 checked against
    `kW4Known` (0.5 s at start): this machine's file (41af76fd..., own corpus 2026-12-09) or the release's file
    (5c2bc46f..., publishable text only, 2026-12-10; 6-10 % slower on C# / JS new code, src/kern/prod README "W4 side
    file from public text"). The start log names the one it loaded.
    Default skip list `kW4DefaultSkip` = `gdn_out,shared,attn_o@11,attn_o@15,attn_o@19` (the gate's choice, src/kern/prod
    README "W4 defaults"): NVFP4 are the GDN in_proj, attention q, k, v, the index q/k projection and o_proj of
    layers 3, 7, 23, 27, 31, 35, 39 (77 matrices, 573.5 MB per pass instead of 1,045.0 MB: K8 997.8 + BF16 47.2);
    GDN out_proj and the shared expert stay K8 (with dense_a8), o_proj 11/15/19 BF16. Forced output dNLL +0.0004
    (budget +0.005), free gate passes. Variables: `NIBBLER_W4_FILE=<path>` another side file (`=rtn`: every matrix by
    RTN at load, a test form), `NIBBLER_W4_SHA256=<hex>` its hash, `NIBBLER_W4_SKIP=<type>[@a[-b]],...` another skip
    list (`none`: nothing skipped; types gdn_in, gdn_out, attn_q, attn_k, attn_o, attn_v, attn_ik, shared).
    **No RTN fallback**: when the side file is missing, unreadable or its hash is wrong, dense_w4 is switched off at
    open (before anything is sized for it), the dense matrices stay K8 / BF16 exactly as in int29, and the start log
    says `WARNING: dense_w4 is OFF: <why>` (stderr and the startup report). A checked file that lacks a matrix (the
    HDCharles file: no index q/k, no GDN _a / _b) gives RTN for that matrix only, with a line in the report. The start
    line `dense_w4: N matrices as NVFP4 (N from the side file), X MB per pass (before Y MB: K8, BF16 Z MB); skip
    <list> (default): M matrices stay K8` is printed also without verbose.
  - **prompt_k8** (2026-12-09, branch pr-promptk8, default on with dense_w4; `CoreOptions::prompt_k8`,
    `NIBBLER_PROMPT_K8=0` off): the dense_w4 matrices that were K8 before (GDN in_proj, attention q, k and o_proj
    of the seven kAttnOLayers: 57 of the 77 by default; also gdn_out if the skip list does not keep it) keep their
    K8 form too, and **prompt chunks run K8 with dense_a8 (the int8 tensor rate), windows run NVFP4**. The BF16-origin
    ones (v, index q/k) and the shared expert stay NVFP4 everywhere. Memory: none extra - convert_stage2 (`both`)
    quantizes K8 first (into the KV pool), writes NVFP4 over the front of the BF16 bytes and copies K8 behind it (at
    the next 256 B; 9/16 + 1 of the 2 bytes per value fit in place). Score mode (A7, the gate) runs the decode form
    (NVFP4), so the gate and `gate_probe identity` measure what decoding does; `NIBBLER_SCORE_FORM=prompt` (gate
    measurements only) scores on the K8 form instead. The start report and stderr print the `prompt_k8:` line.
    **A deliberate exception to A1 (the user's decision):** with prompt_k8 a prompt chunk and a window give
    different bits for the same rows (K8 + int8 rows against NVFP4 + f16 rows). Still exact: chunks of every size
    and split among themselves, windows of every size among themselves, score mode against windows, and every
    path is deterministic (a prefix cached after a K8 read gives the same results every time). Not equal any more:
    a prompt read through chunks against the same prompt through windows, so a resumed conversation (reply decoded
    by windows) is not bit-identical to a fresh full read of it. **Rule: the form of every prompt row depends on the
    request alone** (its prompt and cached prefix), never on the cache's snapshot points, `interleave_chunk`, other
    slots or the scheduler: with prompt_k8, Batch (`start_read`, `Running::windows`) reads the whole rest of a prompt
    through windows when it is at most `window_prompt_max` (32) tokens after the cached prefix, else every piece
    through the chunk path (a piece of 32 tokens or fewer too: the 64-row bucket) - the rule of `Generator::start`.
    (pr-k8fix, 2026-12-10: before, the rule looked at each piece; with a cache the snapshot point at the last turn
    header left a few tokens for windows, so a greedy request with a cache gave other tokens than without one -
    spec_tests engine.) Without prompt_k8 the pieces decide as before (same bits either way). Tests:
    `forward_tests prompt identity` compares K8 chunk reads against 64-token K8 chunk reads and NVFP4 chunk reads
    (prompt_k8_min) bit for bit against 32-row windows when prompt_k8 is on (only windows when off); `forward_tests cache` runs with prompt_k8 off (the cache machinery, fresh = cached), `cache k8` with it on
    (two passes, each with a new cache: same tokens, states and cached counts; and every request with nothing to
    resume equals its fresh read without the cache). Speed and quality: src/kern/prod README "Prompt chunks on K8".
  - **prompt_k8_min** (2026-12-10, branch pr-k8min; `CoreOptions::prompt_k8_min`, `NIBBLER_PROMPT_K8_MIN`, default
    `kPromptK8MinDefault` = 4,096, 0 = K8 for every read): a read shorter than it (Batch: the request's uncached rest,
    decided once in `start_read` as `Running::w4`; `Core::prompt`: the call's length, or its `nv4` argument) runs NVFP4
    chunk graphs (`g_chunk4` / `g_part4`, captured for the buckets such a read can use), the windows' bits: exactly
    the result without prompt_k8. Why: K8 saves only a few ms below 4K tokens, while a short prompt read on K8 changes
    the text the model writes, and on the speed test's new-code prompts (9 texts, A B B A) the drafter kept 4.5 % fewer
    tokens per round (3.92 vs 4.10; ms per round equal), 215-217 vs 225 tok/s. With prompt_k8_min the same requests
    give 4.105 tokens per round and 228.8 tok/s, the K8-off texts. Reads of 4K tokens and more keep K8 (the reading tests
    4K/32K/128K).
- `stage2_from_env()`: `NIBBLER_STAGE2=gdn,attn,attn_q,attn_k,attn_v,attn_o,shared,moe_y,kv8,moe_a8,dense_a8,dense_w4,hc,head` -> those groups (attn =
  all four parts; `stage_name` prints the parts unless all four are on), `NIBBLER_STAGE=2` -> all available,
  `NIBBLER_STAGE=1` -> none (stage 1); nothing set -> `kStageDefault` = the head only, the one group that passed
  the gate (tests/gate/README.md). `Core::stage2()` and the report's `precision:` line say what runs.
  The server (RealEngine, engine.cpp) runs `kStageServe` unless the variables choose: M9 gdn, hc, head, attn_q,
  attn_k, attn_o (seven layers), shared (layers 0..19), and since 2026-12-09 moe_y, each and all together
  through the gate; also since 2026-12-09 (int28) the 8-bit package dense_a8 (form D2) and moe_a8 (form H4),
  +12-14 % prompt speed at 4K-128K against int25, inside the quality budget (S + D2 + E2 + H4 together: KLD 0.0149
  (0.0125 measured against S's ids, tests/gate README), forced output dNLL -0.0011; the kernels: 0.0170, -0.0023).
  To serve without them, set NIBBLER_STAGE2 to the old list `gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y`. Since
  branch pr-w4def also dense_w4 with the calibrated side file and the default skip list (above): forced
  output dNLL +0.0004, 471.5 MB fewer bytes per pass. A NIBBLER_STAGE2 list without `dense_w4` runs as before (the
  int29 form is `gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8`); a missing or wrong side file
  gives that form too, with the warning.
- Conversion at start (`convert_stage2`, after the expert re-layout, before graph capture), each in place with the KV
  pool as staging: K8 matrices are written over the front of their BF16 bytes (1.28 GB left unused in place with
  gdn + attn, reported); hc modules by `hc::convert_e4m3`; the head by `head2_convert` after the drafter's NVFP4
  screen was built from the BF16 head; the drafter then rescores its screened ids with `head2_rescore_ids`
  (src/kern/draft, `DraftModel::head2`). All groups together: 0.05 s.
- K8 runs in every form: `prod8` in window/decode rounds, `prod8_rows` in prompt chunks (32-row slices up to
  `CoreOptions::k8_loop_rows` = 64 rows, above that the int8 tile products of src/kern/prod, which decode the codes
  in shared memory: no scratch; M9 removed the expansion to a 50 MB bf16 scratch).
- Stage-2 head in rounds: `head2` with per-row flags in the control block: `hfull` (exact lse / logprobs: score
  rows, `WindowIn::full_head` = the request wants logprobs, and every row with `CoreOptions::head_exact`, which the window
  identity tests set because they compare whole logits rows) and `hk` (greedy rows without penalties screen for their top 1, the
  others for 20). Debug rounds use `head2_full`.
  `NIBBLER_HEAD_APPROX=C` (1..480, default 128 since 2026-12-09, 0 = off; src/kern/head README "Approximate head"): the
  head screens with an NVFP4 copy of itself (286.1 MB more device memory, built at load) and takes every result from the
  exact values of the C best screened ids. Full rows (logprob requests, `head_exact`) and score mode keep the exact head
  (`Head2::exact_full`: every logit exact), so logprobs cover the whole vocabulary. Studies:
  `NIBBLER_DUMP_H=<file>` makes score mode append every chunk's f32 head input rows h to the file.
- Score mode (`CoreOptions::score`, chunk path required, 254 MB logits scratch): `Core::score(slot, tokens, gather,
  ScoreRows*)` reads the tokens in chunks; per chunk the final mixer read, then the head on every row in blocks of
  256 rows (`prod_rows` on the bf16 rows, or `head2_full` per 32 rows on the f32 rows with the stage-2 head, as
  decode: bf16 rows would be rounded twice and differ from decode) and `score_select` (score.cu: log-sum-exp, exact
  top-256 by radix select, rest mass, log p of the next token, log p of given ids + the mass outside them). The rows
  are the decode path's bits in every stage (`gate_probe identity`, tests/gate). `ScoreRows::experts` returns the
  routed experts of every row and layer; the overload with `force` replays given experts (`moe_prompt`'s
  `MoeLayer::force`, the gate's forced routing; forcing a run's own experts gives its bits again). Gate audit hooks (stage 1 only):
  `NIBBLER_GATE_NULL=n` changes one weight by one ulp (1: layer 0 in_proj_a [0][0], other n: a GDN in_proj weight
  by a hash of n); `NIBBLER_GATE_FAKEQ=gdn.ab,gdn.qkvz,gdn.out,attn.qkv,attn.o` replaces those weights by their
  int8-row values (K8's codes and scale, rounded back to bf16); M9: also `attn.q`, `attn.k`, `attn.v`, `attn.o` with
  options `.gN` (a power-of-two scale per N values of a row), `.bB` (B-bit codes), `.dK` (scale times 1 + K/1000:
  other roundings of the same precision), `@a-b` (attention layers a..b); `NIBBLER_GATE_LAYERS=a-b` converts the attn
  parts and the shared expert in model layers a..b instead of their default layers.

Measured 2026-12-08 (build from ff6ec62 + M7 files + m7b's head/hc; `forward_tests speed 5` rounds at position 490,
`nibbler-run --profile` byte model and pass, `drafted m5` tok/s drafting off / on, through tools\gpu.ps1):

| form | GB per pass | profile pass ms | round W=1 ms | W=8 ms | m5 off / on tok/s | m5 chat/03 tokens/round |
| --- | --- | --- | --- | --- | --- | --- |
| stage 1 | 5.384 | 20.65 | 20.72 | 27.45 | 47.9 / 196.8 | 4.49 |
| gdn (K8) | 4.375 | 16.81 | 16.75 | 24.31 | | |
| attn (K8) | 5.112 | 19.65 | 20.63 | 26.52 | | |
| hc (E4M3) | 5.052 | 19.38 | 19.59 | 27.01 | | |
| head (two-plane) | 4.877 | 19.73 | 20.26 | 27.61 | 52.7 / 211.1 | 4.49 |
| all four | 3.265 | 13.10 | 13.00 | 20.25 | 76.7 / 258.0 | 4.57 |

(gdn, attn, hc rows: one session; the stage 1, head and all-four rows: a second session.) Only the head is on by
default; with all four, `drafted copy` fails on copy/03 (its first token, where stage 1's own margin is 0.93 nats,
flips; the gdn and hc groups each flip it alone, attn and the null candidate do not), and `ref` exceeds the M1
bounds (logits up to 0.47, streams 3.5e-2); window, prompt identity, cache, parallel, greedy and the other drafted
tests pass.

M9 (2026-12-08, build s2 of stage2-more; `nibbler-run --profile 20` pass median of 3 interleaved rounds,
`drafted m5` 3 interleaved rounds, NIBBLER_STAGE2 sets, through tools\gpu.ps1). Bytes = the profile's byte model.

| set | GB per pass | profile pass ms (3 rounds) | m5 drafting off tok/s | chat/03 on tok/s | copy/01 on tok/s |
| --- | --- | --- | --- | --- | --- |
| gdn, hc, head (M8 kStageServe) | 3.537 | 13.86 (13.86, 13.97, 13.85) | 71.3 (71.4, 71.3, 70.5) | 212.5 | 702 |
| + attn_q, attn_k | 3.359 | 13.24 (13.40, 13.24, 13.23) | | | |
| + attn_o (7 layers) | 3.478 | 13.67 (13.68, 13.56, 13.67) | | | |
| + shared (layers 0-19) | 3.474 | 13.74 (13.74, 14.25, 13.74) | | | |
| + all four (M9 kStageServe) | 3.238 | 12.81 (13.00, 12.81, 12.81) | 77.2 (76.6, 77.2, 77.2) | 222.9 | 670 |

The M9 set reads 0.299 GB less per pass and the pass is 1.05 ms (7.6 %) shorter; m5 drafting off +8 %, chat/03 with
drafts +5 %. chat/01 and copy/01 write other text under the M9 set (chat/01 256 tokens instead of 44, copy/01 19.1
tokens per round instead of 22.0 with the same 439/439 golden prefix), so their tok/s are not comparable.

## Measured (2026-12-08, this Surface, forward_tests speed / drafted m5 / prompt speed, through tools\gpu.ps1)

Round at position 490 of copy/01, GPU+host, median of 9 (ms; keep W and keep 1 equal within 0.3 ms):

| W | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 12 | 16 | 24 | 32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ms | 20.4 | 22.3 | 23.4 | 24.0 | 24.6 | 25.9 | 26.8 | 27.9 | 30.5 | 32.4 | 40.9 | 41.3 |
| + drafter | 26.1 | 28.8 | 29.6 | 29.7 | 31.2 | 31.3 | 32.8 | 33.7 | 36.3 | 39.0 | 46.2 | 47.6 |

Greedy, drafting off vs on (DFlash 2 + lookup), output equal token for token:

| case | off | on | tokens / round |
| --- | --- | --- | --- |
| chat/03 new code, 256 tokens | 49.4 tok/s | 140 tok/s | 4.6 |
| chat/01 prose (ends at 108 tokens) | 49 | 60 | 1.8 |
| copy/01 rewrite, 440 tokens | 49 | 588 | 22.0 |

DFlash only: chat/03 (96 tokens) 180 tok/s, 6.0 tokens/round (DFlash rounds 6.3); copy/01 227 tok/s, 7.6.

Prompt through the chunk path (incl. ring commit, median of 3): 64 tokens 1,100 tok/s, 256 2,800, 1,024 4,000,
4,096 4,280, 8,192 3,950, 11,738 (raw/14) 3,890 tok/s; 32-row windows: 695-789 tok/s; M1 60 tok/s. Per 4,096-row
chunk (nsys): hc chunk kernels ~32 %, tile products ~37 %, prod_round_rows 7 %, qsa prompt_sel 6 %, gdn scan 5 %.
M8 (read_chunk writes the 16-bit rows, moe_prompt x16 form): per 4,096-row chunk the rounding passes fall from
36 ms (prod_round_rows 25 + p_round 11) to 17 ms (prod_round_rows of the gdn/qsa outputs, 40 per chunk, left);
nsys 3 chunks 2,807 -> 2,648 ms in one session; prompt 4K 4,667 -> 4,725 tok/s (fast state, 3 + 2 runs).

M6 (2026-12-08, build m6 from a frozen copy of the tree, see Limits; `forward_tests parallel speed`, `cache speed`,
`parallel rounds`, `prompt small`, `parallel interleave`).

Several requests at once: each request gets its own coding task (`code`: C#, C++, JS, Python, Rust, Go, Java, TS,
thinking off), greedy, exactly 512 output tokens per request. The numbers are total tok/s over the decoding time;
wall time including the prompts is within 1 %:

| at once | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| drafts on | 101 | 153 | 238 | 313 |
| drafts off | 38.8 | 79.3 | 139 | 207 |
| tokens per request-round (on) | 3.41 | 3.16 | 3.45 | 3.13 |
| Basalt 0.7.1 (1,536 tokens, sampled, same prompt) | 150 | 231 | 303 | 432 |

With 8 at once, 8 x 4 rows fill the 32-row window, so drafts are capped at 3 per slot. Capping a slot at 3 or 5
rows gave 243 / 296 tok/s at 8 at once (384 tokens), and 4 at once gave 179 / 222 / 211 tok/s with 3 / 5 / 8 rows.
The joint planner's choice is at least as good as these fixed caps.

Chat goldens (natural ends, 66..256 tokens) give 139 / 223 / 205 / 221 tok/s on and 46 / 81 / 133 / 169 off. In
that set the short requests leave the window part-empty.

Round time by slots x rows per slot (`parallel rounds 3`, ms, median; without / with the drafter block for every
slot):

| slots | 1 row | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| 1 | 22.6 / 27.7 | 22.7 / 34.4 | 29.0 / 36.0 | 34.4 / 40.8 |
| 2 | 28.5 / 34.8 | 30.6 / 37.2 | 33.6 / 40.1 | 39.0 / 45.1 |
| 4 | 34.1 / 39.2 | 37.2 / 46.1 | 47.5 / 52.2 | 61.6 / 71.1 |
| 8 | 39.2 / 56.7 | 52.7 / 67.7 | 69.4 / 83.8 | - |

Conversation cache, time to first token:

| case | fresh | cached |
| --- | --- | --- |
| chat/14 turn 2 (11,799 tokens) | 3,088 ms | 92.5 ms (11,776 tokens cached) |
| the same turn 2 sent again | 3,132 ms | 54.5 ms (11,796 cached) |
| agent/01 turn 2 (396 tokens) | 174 ms | 90 ms |
| agent/01 turn 3 (460 tokens) | 184 ms | 92 ms |
| fork from one system prompt | 144 ms | 85 ms |

The first turn of a conversation with a new system prompt pays for its snapshot points: agent/01 turn 1 takes
229 ms instead of 152, because the read runs in three pieces. A snapshot save takes 0.8-1.0 ms.

Prompt-size threshold (`prompt small`, best of 5, ms):

| tokens | 16 | 32 | 33 | 48 | 63 | 64 | 96 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64-row chunk | 38.9 | 50.0 | 51.6 | 57.7 | 62.0 | 62.3 | 70.5 | 104 |
| 32-row windows | 29.3 | 43.0 | 59.9 | 74.3 | 83.9 | 84.4 | 128 | 342 |

For 33-63 tokens the chunk path wins; the threshold of 32 stays.

Interleaving: an 8,192-token read while one writer decodes (no drafts).

| setting | read time | writer rounds during the read | writer gap, longest / mean |
| --- | --- | --- | --- |
| one sub-graph per slice (default) | 2.37 s | 21 | 131 / 109 ms |
| `prompt_slice_ms` 60 | 2.37 s | 21 | 131 / 109 ms |
| `interleave_chunk` 1,024 | 3.95 s | 81 | 59 / 49 ms |

All three rows are from one session; an earlier session measured 2.8-4.7 s for the same reads.

One sub-graph of a 4,096-row chunk takes about 90-110 ms, against the design's estimate of 60 ms.

## Prompt reading, where the time goes (2026-12-08, branch prompt-read)

`forward_tests prompt speed [n ..] [reps=N]` now also reads beyond raw/14's 11,738 tokens (the text repeats; the
context is sized for the longest read), so 32K and 128K reads can be measured. Serving set
(`NIBBLER_STAGE2=gdn,hc,head,attn_q,attn_k,attn_o,shared`), base b113120: 4,898 / 4,287 / 4,048 / 3,764 tok/s at
4,096 / 11,738 / 32,768 / 131,072 tokens (one session, 128K one read).

nsys of a 32K read (8 chunks of 4,096 rows; exclusive kernel time on the critical path, so PDL overlap is not counted
twice), ms per chunk, chunk 0 (positions 0-4K) and a late chunk (28-32K):

| part | chunk 0 | chunk 7 | note |
| --- | --- | --- | --- |
| routed experts (`ExpertFusedT`) | 186 | 223 | 44 % tensor pipe, issue-bound (below) |
| K8 tiles (GDN in/out, attn q/k/o) | 150 | 186 | ~65 TFLOPS |
| hc chunk read: prep / up / down / lo | 115 / 50 / 49 / 5 | 117 / 58 / 52 / 5 | prep DRAM-bound |
| `qsa prompt_sel` | 59 | 144 | selecting rows read 2,051 own cells each; flat above ~12K |
| `gdn scan` | 69 | 79 | 32 of 48 SMs |
| shared down + combine (`SharedDnT`) | 66 | 65 | reads the routed y (DRAM) |
| prod_round_rows (gdn/qsa outputs) | 17 | 17 | removed, below |
| `qsa score_prompt` + `select` | 7 | 54 | grows linearly with the context |
| rest (shared gate+up, dense BF16 tiles, PLE, qsa prep, router, ...) | ~60 | ~70 | |
| chunk wall time | 832 | 1,055 | |

- From chunk 2 on every kernel is ~20 % slower at once (clocks under sustained load), so long reads lose speed even
  where the work per row is constant.
- 32K and 128K add attention: `prompt_sel` (L2-bound, flat once every row selects) and `score_prompt` + `select`
  (linear in the context: ~1.4 ms per 1K of context per chunk; at 128K the last chunks spend ~180 ms there, about
  9 % of a 128K read on average).
- ncu, routed experts at 4,096 rows (kern_moe_tests prompt): tensor pipe 44 % active, issue 40 % of the slots with
  14.5 instructions per HMMA; stalls per issue: wait 2.5, barrier 1.7, math throttle 1.3. One K step of a warp
  (16 HMMA, 32 decode ops) runs ~230 instructions: the loader, ring and chain bookkeeping of tile_core dominate.

Done: GDN r and QSA u are written as bf16 rows by their own epilogues (`Layer::out16` in src/kern/gdn and src/kern/qsa),
so the chunk graph has no `prod_round_rows` pass and no f32 r/u buffer (64 MB). A/B, 3 interleaved rounds, medians:
4,096 tokens 4,922 -> 5,027 tok/s (+2.1 %), 11,738 4,726 -> 4,835 (+2.3 %), 32,768 4,380 -> 4,481 (+2.3 %).

Done (2026-12-09, branch pr-hc): the hc chunk read's prep no longer writes R' (up folds again and stores it), down and
up prefetch the next sub-chunk's R and y rows into L2, lo discards the z partials (src/kern/hc README "Chunk path").
Same bits. Per sub-chunk (nsys, no PDL) prep 92 -> 46 us, down 36.5 -> 46, up 36 -> 48, sum 168 -> 144; chunkspeed
E4M3 2,741 -> 2,300 us per 4,096-row read (-16 %). `forward_tests prompt speed 4096 32768`, serving set, A/B, 3
interleaved rounds, medians: 4,096 tokens 5,066 -> 5,181 tok/s (+2.3 %), 32,768 4,442 -> 4,635 (+4.3 %).

Tried and not kept (kern_hc_tests chunkspeed e4m3, 4,096 rows, base 2,663-2,772 us per read):
- prep of the next 256-row sub-chunk on a second stream beside down/lo/up (two workspaces, events): 2,970-3,045 us,
  slower (prep competes for the SMs and L2 with down and up).
- 512-row sub-chunks: 2,698-3,110 us, no gain.
- branch-free sigmoids in the up epilogue (gdn's `rcp_in_range`, same bits): no gain beyond noise.
- down with 32 x 16 warp tiles (8 warps): 2,651-2,688 us, within noise.

Left, with expected gains (per 4,096-row chunk of ~830 ms at 4K):
- tile_core main loop for the routed experts: done in part (2026-12-09, branch pr-moe: per-thread copy offsets, no
  per-step division or branch, two K steps per barrier; src/kern/moe README): 15.2 -> 11.7 instructions per HMMA,
  the kernel 9.70 -> 8.72 M cycles (-10 %), about 20 ms per chunk. End to end (stage-2 set, 6 rounds, 3 in each
  order, medians): 4,096 tokens 809.6 -> 805.1 ms, 32,768 7,332 -> 7,189 ms (+2.0 %); the pairs move by up to 5 %
  with the GPU clock. The K8 and BF16 tiles share the loop and stayed the same (ncu cycles). An mbarrier
  full/empty ring (all threads loading, or a producer warp) was tried and is slower (src/kern/moe README): the
  barrier stall is mostly a wait for data; deeper prefetch needs more shared memory than 2 CTAs per SM leave.
- long context: `score_prompt` is f32-FMA issue-bound (7 TFLOPS f32); `prompt_sel` streams K and V of a 64-cell
  chunk without overlap (K, then V into the same 32 KB); splitting each into two 16 KB halves (same mma order)
  would overlap loads with compute: maybe 20 % of prompt_sel (~30 ms per chunk above 12K).
- gdn scan on all 48 SMs (branch pr-gdn: +0.5 %, not merged) or overlapped with the out product: the overlap is done
  (2026-12-09, below).

Done (2026-12-09, branch pr-chunk): an 8,192-row chunk bucket (`kChunkBuckets`, `CoreOptions::prompt_chunk` 8,192).
Nothing in the kernels limited the chunk to 4,096: hc's read_chunk loops over 256-row sub-chunks with a fixed
workspace, qsa::prompt scores and selects in 256-row tiles, gdn::chunk scans the rows in place, moe_prompt and the
PLE/tap kernels take any ncap their scratch is sized for; only the score mode's control words had to grow (160 ->
320). Same bits: `prompt identity long` reads 11,738 tokens as 8,192 + 3,546 and as 37 + 8,192 + 3,509, equal to
the 32-row windows. Sub-graphs (reads interleaved with decode rounds) stay at 4,096 rows (`kPartChunk`): an
8,192-row part would take ~200 ms, twice the other slots' wait; the 8,192 bucket has no part graphs. A read that
runs alone (no other slot decoding) takes whole 8,192-row chunks; while others decode it takes 4,096-row chunks in
parts as before (`parallel interleave`, both builds twice: 21 writer rounds during the 8,192-token read, longest gap
96-113 / mean 79-90 ms either way).
- Memory: prompt scratch 0.93 -> 1.80 GiB (streams, rows, products, attention, PLE, MoE scratch: 148 KB per row);
  the device block at the server's settings (8 slots, ctx 196,608, KV 4 GiB, 32 snapshots, `batch_probe report`)
  27.84 -> 28.72 GiB of the 31.99 GiB share (1.0 GiB used by other processes at start). Graph nodes of the prompt
  chunks 19,902 -> 31,985, capture 0.31 -> 0.44 s.
- Speed (`forward_tests prompt speed`, stage-2 serving set + moe_y, base master 66df428 vs new, interleaved in both
  orders, medians of 3 reads per run; tok/s base -> new): 4,500 5,266-5,299 -> 5,502-5,583 (+4.5 %: one padded
  8,192-row chunk beats 4,096 + 404), 5,000 5,369-5,395 -> 5,602-5,621, 6,144 5,463 -> 5,686-5,709 (+4.3 %), 8,192
  5,565-5,570 -> 5,728-5,756 (+3.1 %), 11,738 5,061-5,078 -> 5,158-5,161 (+1.8 %), 16,384 5,059-5,072 ->
  5,194-5,584 (clocks); 4,096 unchanged (5,656-5,683 both). `prompt speed 4096 32768 131072`, 2 runs per build
  in both orders: 4,096 5,660 / 5,686 -> 5,689 / 5,615 (same), 32,768 5,222 / 5,260 -> 5,178 / 5,355 and two more
  pairs 5,169 / 5,338 -> 5,526 / 5,471 (medians of the 4: 5,241 -> 5,413, +3.3 %, the runs spread by 3 %), 131,072
  4,835 / 4,823 -> 4,946 / 4,942 (+2.4 %). Long reads gain less per chunk than 8K: their attention kernels
  (`prompt_sel`, `score_prompt`) work per row and do not amortise.
- Tests (serving set + moe_y): `prompt identity short long` 27 checks, `window` 17,968, `parallel` 22, all passed.
  Score mode reads 8,192-row chunks too: `gate_probe identity --stage` (serving set + moe_y, y-sized scratch) PASS,
  chat/13's 6,118 positions as one 8,192-row score chunk, every row equal to the decode windows' bits.
- The MoE prompt scratch sizes the routed y for f16 when moe_y is in the stage set (`moe_prompt_scratch(..., yfmt)`;
  f32 size without it and for the gate's stage-1 runs NIBBLER_GATE_NULL / NIBBLER_GATE_FAKEQ, which drop moe_y after
  the layout): 0.642 -> 0.392 GiB, device block at the server's settings 28.72 -> 28.47 GiB (0.63 GiB above master).
- Not tried: a 16,384-row bucket (another ~1.5 GiB, too tight for the 32 GiB share).

### GDN out_proj behind the scan (2026-12-09, branch pr-gdnov)

In `record_chunk` the GDN out_proj (K8 tiles in stage 2, BF16 tiles in stage 1) runs behind `gdn::chunk` through a
row gate (src/kern/prod README "Row gate", src/kern/gdn README "Out product behind the scan"): the scan publishes its
finished rows in `cgate` (30 x 64 words, zeroed once at layout), the product launches one CTA per tile in row order,
its first CTAs work on the 16 SMs the scan leaves idle, and its last CTA zeroes the words. Only chunks above
`k8_loop_rows` rows (K8) or 32 rows (BF16) are gated (the 64-row bucket's K8 slices wait for the whole scan, and the
scan then gets no words). `CoreOptions::gdn_gate` (default -1: on unless `NIBBLER_GDN_GATE=0`) switches it. Same
bits: `window` (17,968 checks), `prompt identity short long` (21 + 6), with the stage-2 set + moe_y and with the
default set (gdn in stage 1: the BF16 gated tiles), all passed.
- nsys (4K read, base master and new back to back): per GDN layer in_proj end to out_proj end 3,347 -> 2,807 us
  (scan 17.2 -> 19.1 us per token, out_proj on the critical path 7.8 -> 2.0, both 24.5 -> 20.6); chunk 713 -> 692 ms.
  The scan is slower because the clock steps down a few layers into the read (more SMs busy, more power), so the
  saving is about 4 us per token instead of the 5.8 the idle SMs promised.
- `forward_tests prompt speed 4096 32768`, stage-2 set + moe_y, master int23 (B) and new (N) in the order B N B N,
  then N B N B (another agent used the GPU between runs; the clocks drifted down during the session), tok/s:
  4,096: B 5,693 / 5,826 / 5,331 / 5,400, N 5,814 / 5,618 / 5,950 / 5,579; 32,768: B 5,374 / 5,382 / 5,148 / 5,171,
  N 5,412 / 5,428 / 5,787 / 5,243. Medians 4,096 5,547 -> 5,716 (+3.0 %), 32,768 5,273 -> 5,420 (+2.8 %); the
  neighbouring pairs at 32,768 (leaving out the pair across the drift) +0.7 to +1.8 %, at 4,096 -3.6 to +4.6 %:
  about +1-2 % at 32K, within the noise at 4K.

## Several slots, M8 (2026-12-08, this Surface, through tools\gpu.ps1)

Total tok/s, 256 greedy coding tokens per request (`forward_tests parallel speed 1 2 4 8 code`; 16:
`batch_probe speed 16`), one session, before (M6 build) and after alternated three times, median of 3. The machine
sped up during the session (the M6 runs rose 100 -> 107 at 1 slot); the last two pairs alone give the same picture.

| at once | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| M6 | 100.2 | 162.0 | 217.2 | 257.0 | - |
| M8 | 106.6 | 173.2 | 253.8 | 333.8 | 406.3 |
| tokens per request-round (M8) | 2.88 | 2.94 | 2.93 | 2.75 | 2.04 |

At 16 at once 2.24 rows per slot-round are planned and 83.7 % of the offered drafts are kept (per request
68-96 %). What each part gave (`batch_probe speed 8 16`, same session): one drafter call instead of calls of 4
(8 slots: 4.9 ms instead of 6.4 for commit + round; 16 slots: 6.1 instead of 12.5) is most of the 8-slot gain;
`whole_prompt_max` 256 added about 20 % at 8 and 16 at once (275 -> 330, 328 -> 397), because 10 sub-graphs of a
short prompt cost each decode round a slice; per-slot-count costs gave 0 to +2 % (noise level).

Round time T(n, R) with the drafter block (`batch_probe rounds`, ms, median of 3): 1 slot x 1 row 20.8;
8 x 4 rows 56.0 (52.7 without the drafter); 16 x 1 row 49.2; 16 x 2 rows 63.5. A row costs 0.9-1.0 ms at 8-16
slots, against 0.3-0.6 ms for one slot, so a 64-row bucket buys rows at about 1 ms each. Estimate for 16 slots: 16 x 2
rows = 63.5 ms for 16 x 2.04 tokens (0.51 tok/ms); 16 x 4 rows about 63.5 + 32 x 0.9 = 92 ms for 16 x ~2.9 tokens
(the tokens per request-round of 4-row slots above), 0.50 tok/ms: break-even. At 8 slots 8 x 4 rows already fill
32. hc, moe, head, ple and accept would also need more than 32 rows. Not done.

16 slots fit with the server's sizes (KV 4 GiB, 524,288 context, 32 snapshots; the draft scratch grows to 187.7 MB).

### Several slots, batch-tp (32 slots)

Where a round's time goes (nsys, stage set `gdn,hc,head,attn_q,attn_k,attn_o,shared`, the speed test's shape:
identical requests, T 1 / top-p 0.95 / top-k 20 / seed 42, `batch_probe same`):

| at once | rows | round ms | MoE | dense 8-bit products | hc | GDN window | GDN commit | head | drafter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | ~29 | 45.4 | ~16 | 7.5 | 3.0 | 1.9 | 4.3 | 2.2 | 4.4 |
| 16 | ~32 | 53.7 | 22-24 | 8.2 | 3.9 | 6.5 | 4.9 | 2.2 | 5.2 |
| 32 (32 slots x 1 row) | 32 | 58.7 | 22.5 | 8.7 | 3.7 | 17.2 (in place) | - | 2.1 | - |

The MoE is bound by the expert union (about 86 experts per layer at 32 rows of the same text), the GDN by its
f32 state (2.1 MB per layer and slot, read by the window and read + written by the commit: 3 passes per drafted
slot and round). Host gaps between rounds are 47-84 us. A 32 x 1-row round gives about as many tokens per ms as
16 x 2 rows, so 32 slots pay only a little: the gain is that 17..32 requests no longer wait in the queue.

What changed:
- `kMaxWindowSlots` 32 (QSA slot table `kQsaSlots` 32: slots and leaves never exceed the 32 rows).
- At most 16 drafted slots per window (`kDraftSlotsPerCall`, one `draft_round` call). `Batch` gives the drafter
  block to the first min(16, 32 - slots) drafted slots and none when fewer than 3 rows are left
  (`kMinDraftRows`): a block for one extra row costs more than it adds. Up to 16 slots nothing changes.
- 16-bit rows in rounds of 16 and 32 rows (`kX16Rows`): hc's window read writes the mixed rows as bf16/f16
  (`Read::mixed_bf16`/`mixed_f16`, as `read_chunk`), GDN and QSA outputs are rounded once by `prod_round_rows`,
  and the products take XFmt::x16 (half the bytes of f32 rows per tile pass). Same bits (A1).

Total tok/s, `batch_probe same 1 2 4 8 16` and `same 32 64` (512 tokens each, kv=2, the stage set above), before
(master 2fabd49, at most 16 slots) and after alternated three times, median of 3:

| at once | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 143.0 | 242.9 | 354.0 | 440.1 | 511.6 | 510.6 | 506.3 |
| batch-tp | 143.1 | 244.7 | 360.7 | 450.3 | 524.7 | 525.5 | 526.2 |
| change | +0.1 % | +0.7 % | +1.9 % | +2.3 % | +2.6 % | +2.9 % | +3.9 % |

Rounds of 8-16 rows and more gain from the 16-bit rows (8 at once: 45.2 -> 44.2 ms per round); 32 and 64 at once
from the 32 slots (59.6-60.1 ms rounds of 32 x ~1.03 tokens instead of 56.8-57.9 ms of 16 x 1.89, and no queue).

Not done (estimates from the profiles above): a 64-row window (32 x 2 rows, +13-17 % at 24 and more at once at
best; hc, moe, head, ple, accept and the drafter beyond 32 rows). The lazy GDN commit: done, below.

### Lazy GDN commit (2026-12-08, branch lazy-gdn)

A drafted round used to pass over a slot's f32 GDN state three times per layer: the window kernel read it, then a
commit pass (30 `gdn::commit` kernels after the accept) read and wrote it for the kept rows. Now the slot's next window
replays the kept rows before its own (src/kern/gdn README "Lazy commit"): two passes, and no commit kernels.
- Staging is double-buffered (`Layer::stage_b`, +55.3 MB: 30 layers x 32 rows x 57,600 B). Window n stages its rows
  in buffer `stage_buf ^ 1`; after it, `stage_buf` flips and the kept rows of every non-in-place decode slot wait
  there: `SlotState::pkeep`, `prow0`, `palt` (the second kept row's offset: 1, or the taken leaf's `W + taken - 1`).
  `fill()` writes them into the slot's `gdn::Slot`; the window replays them first.
- Invariant: every pending row comes from the last window. `fill()` gives every slot with pending rows that is not in
  the window an entry of its own with no rows (a flush entry: the window kernel only commits them); with no free entry
  (more than 32 slots) it flushes them first. Prompt chunks, the ring commit and score chunks do not touch the staging.
- `flush(s)` (s = -1: all): a graph of 30 window kernels on `FlushControl` entries. Called before anything reads the
  state directly: `snapshot_save` (so cache saves and the end of a request), `fingerprint`, `save_state`, a prompt
  read or score of the slot (`job_start`: the chunk kernel reads S and hist), `profile`. `reset`, `resume` and
  `restore_state` drop the pending rows (the state is replaced).
- The drafter, the accept and the QSA, PLE and DFlash ring commits do not read the GDN state; the draft tree's taken
  leaf is the `palt` offset. Bits: the replay is the commit's step on the same staged rows (A1/A2): every identity test
  passes unchanged.

Where a decode round's time goes, before (master 11296a2) and after, nsys, `batch_probe same N tokens=512`, the stage
set above, exclusive kernel time on the critical path, median over all decode rounds of the run (ms):

| at once | round base | GDN window + commit base | round lazy | GDN window lazy | GDN saved | share of the round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 19.55 | 0.22 + 0.59 | 21.48 | 0.39 | 0.42 | 2.1 % |
| 2 | 24.64 | 0.81 + 1.25 | 23.51 | 1.19 | 0.87 | 3.5 % |
| 4 | 32.15 | 1.39 + 2.32 | 27.55 | 2.25 | 1.46 | 4.5 % |
| 8 | 43.64 | 2.81 + 4.26 | 41.63 | 4.46 | 2.61 | 6.0 % |

The two runs of each row were minutes apart and the machine's speed drifts (the other families moved by up to 10 %
between them), so only the GDN columns compare. Base at 1 / 2 / 4 / 8 at once: MoE 7.2 / 8.2 / 11.3 / 17.7 ms, 8-bit
dense products 4.9 / 5.6 / 5.7 / 6.1, head 2.1 / 2.4 / 2.5 / 2.5, drafter block + ring + QSA commit 1.9 / 2.5 / 3.9 /
4.4, hc 1.5 / 2.5 / 2.6 / 3.6, GDN prep 0.2-0.4, attention 0.2-1.0. The lazy window moves its state at 220-240 GB/s
from 2 slots on (2 x 2.2 MB per slot and layer), close to the 272 GB/s the GPU reads: hiding the scan's latency
better (more than one CTA per SM) has little left to win there; at one slot the replay runs before
`griddepcontrol.wait` and overlaps the products before it.

Speed, base (master 11296a2) vs lazy, the stage set above, interleaved runs through tools\gpu.ps1, medians.
`batch_probe same N tokens=512`, ms per round and tok/s:

| at once | quiet hour (4 runs each): base | lazy | gain | busy hour (8 runs each): base | lazy | gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 20.30 ms, 144.6 tok/s | 20.00 ms, 147.0 | +1.6 % | 20.6 ms, 143.5 | 20.6 ms, 143.3 | -0.1 % |
| 2 | 23.30 ms, 248.3 | 22.90 ms, 252.8 | +1.8 % | 23.4 ms, 247.4 | 23.2 ms, 248.5 | +0.5 % |
| 4 | 30.15 ms, 365.1 | 29.40 ms, 374.8 | +2.6 % | 30.3 ms, 363.5 | 30.3 ms, 363.5 | 0.0 % |
| 8 | 43.70 ms, 454.6 | 41.90 ms, 474.5 | +4.4 % | 44.2 ms, 450.2 | 42.5 ms, 466.9 | +3.7 % |

In the quiet hour the runs of a kind were within 0.1 ms per round of each other and lazy won every pair; in the busy
hour the second run of each pair was the slower one by up to 5 %, whichever build it was. The quiet gain is below the
nsys estimate (0.3 / 0.4 / 0.75 / 1.8 ms of 0.42 / 0.87 / 1.46 / 2.61 ms saved in GDN kernels); a back-to-back nsys
pair at 4 at once showed the other families 2-5 % slower in the lazy runs, within the drift, not pinned down. Padding
the staging so every later buffer keeps base's 2 MB alignment changed nothing. `forward_tests drafted m5` (4 runs
each, tok/s with drafting): chat/03_code_python 222.0 -> 224.2 (+1.0 %), chat/01_prose_story 96.2 -> 97.6 (+1.5 %),
copy/01_prose_english 678.1 -> 666.9 (-1.7 %: 23 rounds in 0.65 s, one slow run moves it; in that run drafting off
was slow too), total 213.3 -> 214.2. `think_probe N gen 1500` (4 runs each): prompt 0 124.3 -> 130.1 tok/s (+4.6 %),
1 136.7 -> 139.6 (+2.1 %), 2 137.3 -> 139.2 (+1.3 %). Device memory +0.052 GiB (8 slots, 512K context: 24.859 ->
24.911 GiB of the 32 GiB share).

### Round tail (2026-12-08, branch round-tail)

Where a decode round's time goes outside the MoE, base (master c66bc1b), nsys, `batch_probe same N tokens=512`, the
stage set above, exclusive kernel time on the critical path, median over the decode rounds (ms):

| at once | round | MoE | 8-bit dense | head | after the accept (drafter, rings, QSA commit) | hc | GDN window + prep | attention | bf16 dense | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 21.45 | 8.00 | 5.45 | 2.28 | 2.07 | 1.73 | 0.45 + 0.28 | 0.26 | 0.55 | 0.26 |
| 2 | 21.89 | 7.53 | 5.24 | 2.15 | 2.09 | 2.40 | 1.15 + 0.20 | 0.31 | 0.51 | 0.33 |
| 4 | 27.57 | 10.22 | 5.46 | 2.20 | 2.96 | 2.58 | 2.24 + 0.19 | 0.52 | 0.53 | 0.41 |
| 8 | 41.57 | 17.79 | 6.19 | 2.37 | 4.24 | 3.82 | 4.47 + 0.44 | 0.97 | 0.57 | 0.60 |

After the accept, the drafter's own products dominate: the candidate screen (NVFP4 copy of the head, 286 MB) took
1.16 ms at 1 slot (at its byte model) but 1.50 ms at 4 and 2.0 ms at 8, and the block's gate|up / down / fc products
read their 16-64 f16 rows from L2 once per weight tile. `draft_prod_rows` (src/kern/draft "Many-row products") stages
the rows in shared memory once per CTA with prod()'s bits, and the engine writes the drafter taps as f16 (the NVFP4 fc
rounds them so anyway), so its commit's fc goes the same way. No output bit and no draft changes (every product keeps
prod()'s bits; kern_draft_tests rows / check, `draft_probe chat/03_code_python 160` dumps equal).

The same profile with round-tail (ms; the 1-slot run caught a fast phase of the GPU: every family, MoE 8.00 -> 7.19
included, ran about 10 % faster, so only its shares compare):

| at once | round base / new | after the accept base / new | its share base / new | MoE base / new |
| --- | ---: | ---: | ---: | ---: |
| 1 | 21.45 / 19.18 | 2.07 / 1.88 | 9.6 % / 9.8 % | 8.00 / 7.19 |
| 2 | 21.89 / 21.92 | 2.09 / 2.08 | 9.5 % / 9.5 % | 7.53 / 7.56 |
| 4 | 27.57 / 27.14 | 2.96 / 2.40 | 10.7 % / 8.8 % | 10.22 / 10.27 |
| 8 | 41.57 / 40.72 | 4.24 / 3.43 | 10.2 % / 8.4 % | 17.79 / 17.93 |

At 4 at once the screen went 1.50 -> 1.16 ms (8 at once: 2.00 -> 1.30), the commit's fc 133 -> 46 us, gate|up 96 -> 67
us and down 55 -> 39 us per layer. At 2 at once the drafter graph is the 4-slot tier with 16 live rows: the products
run the 32-row variant (its staging and registers sized for 32), and in the round they gained only the fc (74 -> 46
us); gate|up stayed at 60 us although alone it runs 45 -> 32 us at 16 rows (in the round every product runs 30-50 %
slower than alone; not pinned down). At 1 slot gate|up and down gain 5-10 us per layer.

Speed, base (master c66bc1b) vs round-tail, the stage set above, interleaved runs through tools\gpu.ps1, 3 runs each,
medians (paired: geometric mean of the per-run ratios). `batch_probe same N tokens=512`:

| at once | base | new | gain |
| --- | ---: | ---: | ---: |
| 1 | 20.2 ms, 145.8 tok/s | 20.2 ms, 145.8 tok/s | 0.0 % |
| 2 | 23.1 ms, 250.2 | 23.0 ms, 251.2 | +0.4 % (paired +0.2 %) |
| 4 | 29.7 ms, 371.1 | 29.2 ms, 377.2 | +1.6 % |
| 8 | 42.3 ms, 469.6 | 41.7 ms, 477.1 | +1.6 % |

`forward_tests drafted m5` (tok/s with drafting): chat/03_code_python 224.3 -> 224.6, chat/01_prose_story 97.6 ->
97.5, copy/01_prose_english 682.0 -> 681.5, total 215.6 -> 215.9 (1 slot: within noise). `think_probe N gen 1500` with
NIBBLER_SPEC=rs: 141.9 -> 149.4, 129.0 -> 129.0, 139.3 -> 128.4 tok/s, but these move with the number of rounds
(the rs stream is drawn, so its text and its rounds vary from run to run of one build: 528-565 rounds for prompt 2
of base); per round they are 19.80 -> 20.05, 19.69 -> 19.75, 19.73 -> 19.64 ms, i.e. unchanged at 1 slot.

What is left outside the MoE, by expected gain: the hc window kernel (latency-bound at 16-32 rows: 26 us at 1-8 rows,
45 us at 32 against a 15.6 us byte floor; up to 0.5 / 1.1 / 2.0 ms at 2 / 4 / 8 at once if it reached its floor);
gate|up of the drafter at 48-64 rows (5-8 slots) with the chain tree inside the CTA (~0.3 ms at 8); the head
selection's chunk pass fused into the screen product (~0.2 ms at 8, ~0.06 at 4); the drafter commit on a forked graph
branch next to the block (~0.1-0.2 ms).

### MoE decode near the memory bound (2026-12-08, branch moe-decode)

The decode MoE (src/kern/moe README "Decode against the memory bound") ran at 80-91 % of its byte bound: every
kernel one CTA per SM (a barrier id in a register reserves all 16 named barriers), the routed experts reading x as
f32 rows, and a top-k kernel that looped over all pairs per expert. Now the routed kernels and the shared down run 2
CTAs per SM, the routed gate+up reads x as f16 rows written once per call, and the top-k groups with
`__match_any_sync`: 87-94 % of the bound, MoE per round 7.72 / 8.37 / 10.93 / 17.52 -> 7.37 / 8.02 / 10.07 / 15.78 ms
at 1 / 2 / 4 / 8 at once (nsys). Same bits: every identity test passes unchanged. `Core::last_experts` reads the
top-k kernel's `nexp` (distinct experts) instead of the job count (equal with jobs of up to 32 pairs).

Speed, base (master c66bc1b) vs new, the stage set above, interleaved runs through tools\gpu.ps1, medians.
`batch_probe same N tokens=512` (6 runs each), ms per round and tok/s:

| at once | base | new | change |
| --- | ---: | ---: | ---: |
| 1 | 20.2 ms, 145.8 tok/s | 19.9 ms, 148.1 | +1.5 % |
| 2 | 22.9 ms, 251.8 | 22.9 ms, 253.1 | +0.5 % |
| 4 | 29.6 ms, 372.2 | 28.9 ms, 381.4 | +2.5 % |
| 8 | 42.1 ms, 472.2 | 40.3 ms, 492.6 | +4.3 % |

At 2 at once the pairs went both ways (-2.5 to +0.5 ms per round); nsys shows the round 21.93 -> 21.62 ms (MoE 7.53 -> 7.21).
`forward_tests drafted m5` (3 runs each, tok/s with drafting): total 216.7 -> 217.9 (+0.6 %), chat/03_code_python
225.8 -> 220.4, chat/01_prose_story 98.1 -> 99.3, copy/01_prose_english 685.0 -> 707.5. `think_probe N gen 1500`
with NIBBLER_SPEC=rs (3 runs each; sampled, so rounds and kept drafts differ from run to run): prompt 0 147.7 ->
138.2 tok/s, 1 127.1 -> 129.0, 2 140.3 -> 138.0 (geometric mean of the pairs +1.3 to +2.2 %): within the noise.

### Dense products with several CTAs per SM (2026-12-08, branch dense-bar)

The 1..32-row dense products (`prod()` for BF16 / NVFP4, `prod8()` for K8) had their chain-sum barrier id in a
register, which reserves all 16 named barriers: one CTA per SM. They now use constant ids (src/kern/prod README
"Barriers"), and `ProdLaunch::sm` / `Prod8Launch::sm` choose one CTA per SM or as many as fit, by measurement. Alone,
small matrices gain a lot from several CTAs (K8 k_proj +9-35 %, NVFP4 drafter-size matrices +46-98 %) and large ones
lose (BF16 8192x2048 -12 %), so large BF16 and K8 matrices keep one CTA per SM. Only in the 32-row bucket (4 and 8
at once) do the K8 matrices of 8,192 rows and more (GDN in_proj, q_proj) run one group per CTA with several CTAs
per SM. In the round the 2048x4096 K8 matrices were slower that way (35 -> 51-53 us per call), although alone they
gain, so they stay.

nsys, `batch_probe same 8 tokens=512`, the stage set above, two interleaved pairs: 8-bit dense products 6.20 / 6.17
-> 5.90 / 5.88 ms per round (GDN in_proj 120 -> 113 us per call), round 38.82 / 38.86 -> 38.48 / 38.45 ms. At 1 at
once the small products after q_proj (k_proj, v, index key) now run beside it: q_proj 64 -> 78 us, the small ones
6 -> 3 us per call, the same sum per round. Same bits: every identity test passes unchanged.

Speed, base (master 9cf65f9) vs new, the stage set above (think_probe also NIBBLER_SPEC=rs), 4 interleaved rounds,
medians and the geometric mean of the paired ratios. Other agents built on the CPU meanwhile: single runs of either
build were up to 8 % slow (`same 1` 134.5-149.3 tok/s for base, 138.1-148.4 for new).

| test | base | new | median | paired |
| --- | ---: | ---: | ---: | ---: |
| `same 1`, ms per round / tok/s | 20.1 / 146.8 | 20.1 / 146.6 | -0.1 % | +0.4 % |
| `same 2` | 23.4 / 247.6 | 23.0 / 251.0 | +1.4 % | +0.8 % |
| `same 4` | 29.9 / 368.4 | 28.6 / 384.9 | +4.5 % | +2.6 % |
| `same 8` | 41.7 / 477.1 | 39.6 / 501.9 | +5.2 % | +3.4 % |
| `drafted m5` total, tok/s | 215.0 | 211.8 | -1.5 % | 0.0 % |
| m5 chat/03_code_python | 225.3 | 223.7 | -0.7 % | +0.5 % |
| m5 chat/01_prose_story | 97.0 | 94.0 | -3.2 % | -1.1 % |
| m5 copy/01_prose_english | 676.0 | 711.0 | +5.2 % | +4.7 % |
| think_probe 0 / 1 / 2, tok/s | 143.2 / 123.7 / 139.2 | 137.2 / 125.3 / 137.8 | -4.2 / +1.3 / -1.0 % | -3.6 / +2.3 / +1.9 % |

At 1 and 2 at once the change is within the noise (as nsys says: the bytes did not change, they only moved between
neighbouring kernels). At 4 and 8 at once the 32-row bucket gains, by nsys about 0.3 ms per round (~1 %); the A/B
pairs say +2.6 / +3.4 %, more than nsys, so part of that is likely noise.

### Expert-aware row trimming: does not pay (2026-12-09, branch pr-trim)

The idea (docs/research/decode-techniques.md item 5, HybridSpec's router boundary): after an early router, cut the
trailing draft rows whose new experts cost more than their chance is worth. Measured offline first, so nothing was
built. `NIBBLER_TRIM_STATS=<file>` (measurement, off by default) taps every row's 8 experts of all 40 layers after
each MoE call into mapped memory (`Core::expert_stats`), makes the Generator offer all 7 DFlash drafts (match mode),
and appends per round the rule's own count d*, the accepted drafts, the calibrated chances c_j and the experts.
Replay: tokens = min(accepted, d) + 1; round time = the `RoundCost` prior table plus 6.7 us (1.77 MB at 265 GB/s)
per (layer, expert) of this round's union above the mean union for its row count. Stage set
`gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8`, greedy, `forward_tests drafted m5 dflash` (243
rounds) and `drafted chat dflash` (278 rounds):

| row j | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m5: new experts per layer (sd) | 4.21 (0.86) | 3.51 (0.83) | 3.18 (0.93) | 2.95 (0.93) | 2.72 (0.98) | 2.48 (0.96) | 2.28 (0.95) |
| m5: row emitted / calibrated chance | 0.69 / 0.70 | 0.48 / 0.52 | 0.40 / 0.43 | 0.37 / 0.38 | 0.32 / 0.35 | 0.31 / 0.32 | 0.27 / 0.29 |
| m5: new experts, row emitted / not | 4.33 / 3.93 | 3.65 / 3.38 | 3.46 / 3.00 | 3.08 / 2.87 | 2.75 / 2.70 | 2.49 / 2.47 | 2.32 / 2.27 |
| chat: new experts, row emitted / not | 4.43 / 3.99 | 3.90 / 3.53 | 3.71 / 3.29 | 3.58 / 2.95 | 3.16 / 2.75 | 3.06 / 2.55 | 3.11 / 2.36 |

| rule (replayed tok/s) | m5 | chat |
| --- | ---: | ---: |
| the E/T rule as served (d*) | 138.2 | 96.5 |
| E/T + cut by the round's exact expert union of all 40 layers (oracle, free) | 138.4 (+0.2 %) | 96.8 (+0.3 %) |
| E/T + cut by layers 0 / 0-1 / 0-3 / 0-7 (rest extrapolated, best fit) | 0.0 / 0.0 / 0.0 / 0.0 % | 0.0 / -0.1 / 0.0 / -0.1 % |
| offer 7, cut by the oracle | +0.1 % | +0.1 % |
| offer 7, cut by layer 0 | -0.6 % | -0.7 % |

At 9.5 us per (layer, expert) instead of 6.7 the oracle reaches +0.5 %. Why: the spread of a row's new experts
(sd about 0.9-1.1 per layer, ±0.25 ms) is small beside the spread of its chance, which the E/T rule already uses;
rows that are accepted touch more new experts than refused ones (a cut by experts hits the wrong rows); and early
layers predict the round's union poorly (r = 0.50-0.56 from layer 0, 0.71-0.80 from layers 0-7). HybridSpec's x1.06
is against a fixed draft count, which the E/T rule already beats. Not worth a device kernel; nothing changed in serving.


### Small serial kernels of the decode round (2026-12-09, branch pr-dfuse)

`docs/research/decode-round-profile.md`: nsys of a 1-request and a 4-request round kernel by kernel (exclusive time
against each kernel's bytes). There are no idle gaps between kernels (PDL hides every launch); the time above the
byte floor is kernels running below DRAM speed, the largest of them the dense_a8 quantization (77 calls, 0.70 ms of a
20.9 ms round), then the MoE start (router -> top-k -> shared gate+up, ~0.4 ms over its bytes), GDN prep + window
and attention. Three changes, all with the same bits:

- The quantization in front of the int8-row products takes a warp per (row, 256-value step) for windows (src/kern/prod
  README "Quantization of decode windows").
- The MoE start runs as one kernel (src/kern/moe README "Decode start in one launch").
- From 16 rows on, `round_z` (r / u rounded into Z16 for the products) is skipped when the next product is an 8-bit
  one with int8 rows: its quantization reads the f32 rows and rounds them to bf16 itself, the same values.

Identity (serving set, `NIBBLER_STAGE2=gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8`):
`forward_tests window` 17,968 checks, `prompt identity short` 21, `cache` 43, `parallel` 22, `drafted m5` 4 (golden
greedy prefix 439/439, the same drafts kept as before) passed; `kern_moe_tests check` and `prompta8q`, `k8_tests
a8gcheck` pass.

Speed, base (master 076688c) vs new, `batch_probe same N`, order A B B A A B B A, 15 s apart, a quiet machine (52-53
C, 2,340 MHz before every run), ms per round and tok/s:

| at once | base runs | new runs | base median | new median | gain |
| --- | --- | --- | ---: | ---: | ---: |
| 1 (512 tokens) | 20.6 20.0 20.0 19.7 ms | 19.6 19.3 19.5 19.3 ms | 20.0 ms, 158.1 tok/s | 19.4 ms, 162.8 tok/s | +3.0 % |
| 4 (256 tokens each) | 31.7 31.7 31.7 31.8 ms | 31.1 31.1 31.1 31.1 ms | 31.7 ms, 336.1 tok/s | 31.1 ms, 342.9 tok/s | +2.0 % |

The new build won every pair. Per nsys the round lost 0.8 ms at 1 at once (quantize -0.5, MoE start -0.33) and about
1 ms at 4; the A/B shows 0.6 ms at both.

Not kept: an L2 prefetch of out_proj's weights by GDN prep (bulk prefetches hold prep's CTAs until the lines arrive,
per-line prefetches queue ahead of its loads: prep lost more than out_proj gained), and the start kernel with
several CTAs per SM.

## Model view (2026-12-14, branch pr-routes)

`GET /api/routes` (src/server/README.md "Model view") shows per written token the 8 routed experts of all 40 MoE
layers. How the engine gets them without costing tokens per second:

- GPU: `kern::MoeLayer::route` / `route_ld`. The top-k body (decode `start_kernel`'s last router CTA, or `topk_kernel`
  with dense_a8) already stores each row's 8 experts into the scratch's `idx`; beside that store it writes them as
  bytes to `route[row * 320 + layer * 8 + rank]`, a 10 KB pinned mapped buffer (`Core::routes()`, [32][40][8]). Set in
  the full windows' graphs only (decode, score; not prompt chunks, which run `moe_prompt`, nor the debug graph). No
  node, no launch, no sync, no allocation: per round rows x 8 bytes per layer more (at most 256 B per layer, 10 KB per
  round) from 8 lanes of one warp, stores nothing waits on. Always on (not gated): the cost is far below anything
  measurable, and a gate would need a graph update or a device flag read in the kernel, which costs more than the store.
  The arithmetic is untouched (the same bits; the orchestrator's identity run checks it).
- Host: after `Core::window` returns (it waits for the done word, so the buffer is complete), `Batch::decode_round`
  takes per slot the kept rows and the tokens they processed (`route_rows.h`, before `finish()`, whose next drafts
  overwrite the leaves the spans point at), and after `finish()` pushes one record per row, cut to the tokens
  delivered (the host cut of stop ids beyond kMaxStopIds). Only while the route log is watched (read in the last 2 s);
  else the round's extra host work is one `steady_clock` read. Watched: about 4 records x 64 ns per round.
- Mapping (route_rows.h, tests/engine engine_routes_tests): row j of a slot processes the token at p + j; kept rows
  0..keep-1 hold the anchor and the kept drafts (row j >= 1 ran t_{j-1}); a kept leaf (taken > 0, keep 2): its own row
  W + taken - 1 after the chain ran t_0 = the leaf; forced rounds keep every row.

## Tests (`tests/forward`)

- `ref`, `golden`, `greedy` as in M1. `window [short|long|pair]`: every W in 1..32 and every k against the 1-row path
  (logits bits and fingerprints incl. the DFlash ring). `drafted [copy|copy2|chat|sampled|code|m5] [lookup|dflash]`:
  drafting on == off (greedy and T 0.7), golden prefixes, tokens per round by source. `prompt identity [short|long]`:
  chunked prompt of 1, 100, 2,051, 4,096, 11,738 tokens (also split at odd positions) == 32-row windows: states and
  6 following decode steps bit-identical. `prompt speed [n ..]`, `speed [reps]`: the tables above.
- M6 (`m6_tests.cpp`):
  - `cache [identity]` (41 checks): turns 2 and 3 of agent/01, agent/07 and chat/03, a fork from one system prompt
    and eviction (13 conversations in a pool of 12 snapshots), each with and without the cache. Tokens and the
    state fingerprint (GDN, TAIL, KV, PLE ring, DFlash ring) must be equal bit for bit, and the cached tokens as
    expected.
  - `cache speed`: the chat/14 TTFT above.
  - `parallel [identity]` (22 checks): 4 different chat prompts at once == each alone (tokens and states); greedy
    and sampled mixed; 2 requests arriving while 4 decode; one cancelled after 5 rounds.
  - `parallel speed [n ..] [nodraft] [code] [tokens=T] [rows=R]`, `parallel rounds [reps]`, `parallel interleave`,
    `prompt small`: the tables above.
- M8 (`think_tests.cpp`), the server's think cases on the real engine:
  - `think [batch]` (92 checks, 17 s): wrap-up at a budget of 60 (greedy, sampled T 0.7, drafting off == on),
    a 60-id forced run (long wrap-up + call opening, split over rounds), an end token inside the thinking (a turn
    sent with `thinking` set after its `</think>`), a loop of 8 equal tokens, the opening after the model's own
    `</think>`, budget + opening. Each against the contract, and the model's tokens after the engine's own ids must
    equal a reference request (prompt + the delivered ids, no ThinkControl, same sampling) read fresh and through the
    cache. Four cases at once == each alone; four 136-id forced runs at once (the batch trims the rows) == alone.
  - `think cache` (37 checks): the next turn after a reply with a wrap-up, an end-token close, a split forced run,
    a loop close: resumed from the cache == read fresh (tokens and state fingerprints), cached up to the reply's end.
  - `think engine` (6 checks): through `fp4::Engine`: `think_control()`, TokenInfo of forced ids, `predicted_n`,
    two requests at once.
- M9, the draft tree: `tree_tests [greedy|sampled|parallel]` (own executable, 55 checks, about 2 minutes for all
  three: run them one by one): with both leaves in every drafted round (`GenConfig::tree = 2`) the tokens equal
  undrafted decoding and the state after the request (fingerprint incl. the DFlash ring) equals the drafted run
  without leaves; chat/01-10 greedy, T 0.7 seeds 1, 2 and the speed test's T 1 / top-p 0.95 / top-k 20 / seed 42;
  four sampled and greedy requests at once through `Batch` == each alone. Every other test above also passes with
  `NIBBLER_TREE=2` (leaves in every drafted round of every Generator).

## Limits

- Several slots are bounded by the 32-row window: at 16 slots each gets at most 1 draft, above 16 slots the
  slots beyond 32 - 16 get none (32 slots: 1 row each). A 64-row bucket does not
  pay by the M8 measurements (see "Several slots, M8"): above 16 rows a row costs 0.9-1.0 ms at 8-16 slots, more
  than the tokens a 3rd-4th draft per slot adds; it would also need hc, moe, head, ple and accept beyond 32 rows.
- Cancellation is honoured between rounds and between prompt sub-graphs. There is no device latch for a round in
  flight (A12's mapped flag).
- The cache matches token ids only. A client that re-spells earlier text (another tokenization of the same bytes)
  gets a shorter match.
- Prompt reading is at 5,800-6,500 tok/s (2026-12-10: 6,070 / 6,232 / 5,826 at 4K / 32K / 128K), just around the
  6,500 target. The time is in the kernels (hc read_chunk, expert and tile products, GDN); the engine adds the ring
  commit (~15 ms per prompt). Prompts of 33..63 tokens run a 64-row chunk.
- hc::setup takes ~38 MB of device memory: it runs before the arena so the placement check sees only the arena.
  Prompt scratch ~1.55 GiB (8,192-row chunks, y as f16).

## Not yet

Sampling over the full vocabulary; prompt reads of several slots in one chunk; a learnt
T(slots, rows) per machine (M8 has a measured table with one learnt factor).
