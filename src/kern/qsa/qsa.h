// Kernels of the full-attention block with the QSA indexer (spec 03, design A3, A11, A17, A19 stage 1): everything of
// one of the 10 attention layers between its input products (q_proj, k_proj, v_proj, index_qk_proj, done by the prod
// family) and o_proj (prod again). One arithmetic for every path: a row's bits depend on its own inputs and position.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::qsa {

// Model sizes (spec 03 section 2).
inline constexpr int kLayers = 10;        // full-attention layers (model layers 3, 7, ..., 39)
inline constexpr int kHeads = 16;         // query heads; head h reads key/value head h / 8
inline constexpr int kKvHeads = 2;
inline constexpr int kDim = 256;          // head width
inline constexpr int kQg = 2 * kHeads * kDim;   // q_proj rows: per head 256 query rows, then 256 gate rows (8192)
inline constexpr int kKv = kKvHeads * kDim;     // k_proj and v_proj rows (512)
inline constexpr int kIdxHeads = 4;       // index query heads
inline constexpr int kIdxDim = 128;       // index head width
inline constexpr int kIk = kIdxHeads * kIdxDim + kIdxDim;   // index_qk_proj rows: 4 queries, then the key (640)
inline constexpr int kGroup = 4;          // tokens per index group
inline constexpr int kBudget = 512;       // groups a row selects once it sees more than 512 complete groups
inline constexpr int kOut = kHeads * kDim;      // gated attention output u, the input of o_proj (4096)

// Softmax plan (A3): a row's cells (ascending positions: every cell 0..T-1 while T <= 4 * budget + 3, else its
// selected groups in ascending order, then the open group's 0..3 cells) are cut into chunks of kChunk cells, merged
// in ascending order by a fixed recurrence (qsa.cu). The plan depends only on the row's own T, never on the window,
// the prompt chunk or the other rows. A3 says 512 cells per chunk; 64 is the measured choice (README).
inline constexpr int kChunk = 64;
inline constexpr int kMaxChunks = (kGroup * kBudget + 3 + kChunk - 1) / kChunk;   // 33

// KV pool page (A17, A19 stage 1): kPageTokens positions of all 10 layers. Per layer one block:
//   K  [kv head][cell][256] BF16       cell = position mod 256; K after norm and rotation (spec 03 4.5)
//   V  [kv head][cell][256] BF16       the raw projection
//   KG [group][128] f32                group key of the 64 groups of the page (spec 03 4.7), group = position / 4
// 21,760 bytes per token over the 10 layers, as A9/A19 budget it.
inline constexpr int kPageTokens = 256;
inline constexpr size_t kCellBytes = (size_t)kDim * 2;                                     // 512
inline constexpr size_t kLayerK = 0;
inline constexpr size_t kLayerV = (size_t)kKvHeads * kPageTokens * kCellBytes;            // 262,144
inline constexpr size_t kLayerKg = 2 * kLayerV;                                            // 524,288
inline constexpr size_t kLayerBytes = kLayerKg + (size_t)(kPageTokens / kGroup) * kIdxDim * 4;   // 557,056
inline constexpr size_t kPageBytes = (size_t)kLayers * kLayerBytes;                        // 5,570,560

// The int8 KV page (A19 stage 2, stage-2 group kv8, Layer::kv8; the format is fixed per server start). Every K and V
// value of a cell is an int8 code c in -127..127 times a power-of-two scale 2^e shared by kKv8Group values of the cell
// (e in -100..122, one int8 per group): c 2^e is exactly a bf16 (8 significant bits), so the kernels decode a cell to
// bf16 in shared memory and run the unchanged bf16 arithmetic on it. Codes are stored biased (c + 128, a byte). e is
// the smallest exponent with amax <= 127 2^e over the group (at least -100), c = rint(x 2^-e) (RN even), computed once
// when prep writes the cell. Per layer one block:
//   K8 [kv head][cell][256] u8 | V8 the same | KE [kv head][cell][4] i8 | VE the same | KG [group][128] f32
// A cell's index c' = j * 256 + position mod 256; K8 row at c' * 256, its exponents at kLayerKe8 + c' * 4 (V: + kLayerV8,
// + kLayerVe8). 11,680 bytes per token over the 10 layers (stage 1: 21,760).
inline constexpr int kKv8Group = 64;
inline constexpr int kKv8Exps = kDim / kKv8Group;                                          // 4 per cell and head
inline constexpr size_t kCell8 = kDim;                                                     // 256
inline constexpr size_t kLayerV8 = (size_t)kKvHeads * kPageTokens * kCell8;               // 131,072
inline constexpr size_t kLayerKe8 = 2 * kLayerV8;                                          // 262,144
inline constexpr size_t kLayerVe8 = kLayerKe8 + (size_t)kKvHeads * kPageTokens * kKv8Exps; // 264,192
inline constexpr size_t kLayerKg8 = kLayerVe8 + (size_t)kKvHeads * kPageTokens * kKv8Exps; // 266,240
inline constexpr size_t kLayerBytes8 = kLayerKg8 + (size_t)(kPageTokens / kGroup) * kIdxDim * 4;   // 299,008
inline constexpr size_t kPageBytes8 = (size_t)kLayers * kLayerBytes8;                      // 2,990,080
__host__ __device__ inline constexpr size_t page_bytes(bool kv8) { return kv8 ? kPageBytes8 : kPageBytes; }
__host__ __device__ inline constexpr size_t layer_bytes(bool kv8) { return kv8 ? kLayerBytes8 : kLayerBytes; }
__host__ __device__ inline constexpr size_t layer_kg(bool kv8) { return kv8 ? kLayerKg8 : kLayerKg; }

// TAIL of one slot (spec 03 5.1, A11): raw index keys of the open group, f32, [layer][4][128]; entry q mod 4 holds
// position q's key (entries 0..2 are used). Written only by commit(); part of a conversation snapshot (A17).
inline constexpr size_t kTailFloats = (size_t)kLayers * 4 * kIdxDim;                      // 5,120 floats

// One slot's rows in a window. Rows of a slot are consecutive window rows at consecutive positions. The table lives
// in device or mapped memory, so one captured graph serves every round (F3).
//   row0, nrows, pos0, state: written by the host before the graph launch; kernels read them BEFORE
//                             griddepcontrol.wait.
//   keep, take:               may be written earlier in the same graph (accept); read after the wait (commit only).
//   anchor, delta:            host, read before the wait.
// Cells (KV cell, page, group, TAIL entry, the dense/selecting border) are pos0 + i. The rotary position of row i is
// pos0 + i + delta on all three axes, its group key's (((pos0 + i) & ~3) + delta): media before the slot's rows
// shift text positions by delta <= 0 (spec 16 3.3, 3.7; design vision 3.2). 0 for text-only sequences. Rows whose own
// or group-start cell lies in an image take Layer::pos3 instead.
// The draft tree (README "Leaves"): a leaf is an entry of its own {row0 = its window row, nrows 1, pos0 = p + 1,
// keep 0, state and delta = its slot's, anchor = 1 + the window row of position p (its slot's row 0)}: another
// candidate for position p + 1 beside the slot's row 1. Its K, V cells and its group key go to Layer::leaf_kv (never
// into the pool), it reads them from there and everything below p + 1 from the pool; the members of its group key at
// position p come from the anchor's row. The slot's own entry gets take = 1 + the leaf's window row when the accept
// keeps that leaf (keep = 2): commit() then writes the leaf's cells, group key and raw key at p + 1.
struct Slot {
    int32_t row0;    // first window row of this slot
    int32_t nrows;   // rows of this slot in the window; 0 = slot not in this window
    int32_t pos0;    // position of row0 = tokens already committed (text: position = cell index)
    int32_t keep;    // rows commit() keeps, 0..nrows
    int32_t state;   // the slot's page-table row and TAIL block
    int32_t anchor;  // 0, or (a leaf entry) 1 + the window row of its parent at position pos0 - 1
    int32_t take;    // 0, or (written by the accept) 1 + the window row of the leaf the commit keeps at pos0 + 1
    int32_t delta;   // rotary position minus cell of this slot's rows (0 without media; see above)
};
static_assert(sizeof(Slot) == 32, "the engine copies the slot table as 32-byte entries");
// A leaf's cells in Layer::leaf_kv, per window row r: K of kv head j at r * kLeafCell + j * kCellBytes, V at
// kLayerV + the same, the group key [128] f32 at kLeafKg + r * 512. kLeafKvBytes(rows) per layer.
// kv8: the cells as in a kv8 layer block with c' = 2 r + j (K8 at c' * 256, V8 at kLayerV8 + c' * 256, exponents at
// kLayerKe8 / kLayerVe8 + c' * 4); the group keys at kLeafKg as above.
inline constexpr size_t kLeafCell = 2 * kCellBytes;
inline constexpr size_t kLeafKg = kLayerV + 32 * kLeafCell;
inline constexpr size_t kLeafKvBytes = kLeafKg + 32 * kIdxDim * 4;   // rows of a window <= 32
static_assert(kLayerVe8 + 64 * kKv8Exps <= kLeafKg, "kv8 leaf cells overlap the leaf group keys");

// Norm weights of one layer as stored in the checkpoint (BF16 bits; the gain is 1 + weight), device pointers.
struct Weights {
    const uint16_t* q_norm;    // self_attn.q_norm.weight [256]
    const uint16_t* k_norm;    // self_attn.k_norm.weight [256]
    const uint16_t* iq_norm;   // self_attn.indexer.q_layernorm.weight [128]
    const uint16_t* ik_norm;   // self_attn.indexer.k_layernorm.weight [128]
};

// Everything one layer's kernels touch. Row r of the window is row r of every [rows][..] buffer.
struct Layer {
    int layer;                    // 0..9, which full-attention layer: block of every page, block of every TAIL
    int budget;                   // groups selected above the budget: kBudget for the model (tests use smaller)
    Weights w;
    // Products of this layer's input x (f32, row strides in floats). May point into one [rows][...] buffer.
    const float* q;  int ld_q;    // q_proj output [rows][8192] (query and gate per head)
    const float* k;  int ld_k;    // k_proj output [rows][512]
    const float* v;  int ld_v;    // v_proj output [rows][512]
    const float* ik; int ld_ik;   // index_qk_proj output [rows][640]
    // KV pool: page p of the pool at pool + p * kPageBytes; the page of position t of a slot is
    // pages[state * ld_pages + t / 256]. Pages for every position of the window must be mapped before the launch.
    uint8_t* pool;
    const int32_t* pages;  int ld_pages;
    float* tail;                  // TAIL blocks, slot state s at tail + s * kTailFloats
    // Window scratch, sized for rows_cap rows (see scratch_* below). qn and iq may be shared by all layers;
    // rwin must live until commit(), one per layer.
    float* qn;                    // [rows][16][256] normalised, rotated queries (nullptr: no attention, KV only)
    float* iq;                    // [rows][4][128] index queries (nullptr: no selection; only with KV-only prep)
    float* scores;  int ld_scores;   // [rows][ld_scores >= groups of the longest row] unscaled group scores
    int32_t* sel;                 // [rows][kBudget] selected groups, ascending (the first budget of each row)
    uint32_t* hist;               // [rows][256] counts of the scores' top byte (zeroed by prep, filled by score)
    float* part_o;                // [rows][16][kMaxChunks][256] chunk partial outputs
    float* part_ml;               // [rows][16][kMaxChunks][2]   chunk maximum and sum
    float* rwin;                  // [rows][128] raw index keys of the window rows (this layer)
    float* out;  int ld_out;      // u [rows][4096], the input of o_proj
    const Slot* slots;  int max_slots;
    uint8_t* leaf_kv = nullptr;   // kLeafKvBytes of this layer: the leaves' cells (windows with leaves only)
    // Optional: u rounded once (RN) to bf16 [rows][4096] at stride ld_out16, the o_proj input as prod_round_rows
    // makes it (K0 / K8 rows). prompt(): u goes only there (out is not written); forward() (windows, the merge):
    // u goes to out AND there, so the engine needs no rounding pass before an NVFP4 o_proj.
    uint16_t* out16 = nullptr;
    int ld_out16 = 0;
    bool out16_h = false;   // with out16: f16(bf16(u)) (an NVFP4 o_proj, engine dense_w4: prod.h prod_round_rows_bh)
    // KV format (A19): false = BF16 pages (stage 1), true = int8 pages (kv8, page_bytes(true)); the same for every
    // layer, every kernel and the leaves.
    bool kv8 = false;
    // Gate emulation of kv8 (tests/gate): BF16 pages whose K, V values prep rounds to the kv8 values (int8 codes times
    // a power-of-two scale per kvq values, kvq in {8, 16, 32, 64, 128, 256}); 0 = off. With kvq = kKv8Group the cells
    // hold exactly the bf16 values kv8 decodes to.
    int kvq = 0;
    // Three-axis rotary positions (M-RoPE, spec 16 3.1-3.3, 3.7) of prompt chunks that touch an image; both nullptr
    // in window graphs. Device memory, written before the graph launch, read by prep BEFORE griddepcontrol.wait.
    //   pos3:    [rows][8] int32 per window row r: own (t, h, w), then (t, h, w) of the group's first cell (r's cell
    //            & ~3), then 2 spare. Frequency i (lane i of prep) takes axis i mod 3: 0 t, 1 h, 2 w.
    //   pos3_on: one word; nonzero: every row of the launch takes its positions from pos3 (Slot::delta is ignored),
    //            0: the slot table's pos0 + i + delta as without the table.
    // t = h = w = p gives exactly the bits of the one-axis position p (spec 16 3.8).
    const int32_t* pos3 = nullptr;
    const int32_t* pos3_on = nullptr;
};

// Commit of all 10 layers after accept (A11): TAIL <- raw keys of positions 4 floor(n'/4) .. n'-1, n' = pos0 + keep.
// With take: the leaf's raw key from rwin, its K, V cells and group key from leaf_kv into the pool at pos0 + 1.
struct Commit {
    const Slot* slots;  int max_slots;
    float* tail;
    const float* rwin;  size_t rwin_layer_stride;   // layer l's rwin at rwin + l * rwin_layer_stride
    uint8_t* leaf_kv = nullptr;  size_t leaf_layer_stride = 0;   // layer l's leaf_kv (windows with leaves)
    uint8_t* pool = nullptr;  const int32_t* pages = nullptr;  int ld_pages = 0;
    bool kv8 = false;   // the pool's format (Layer::kv8)
};

// Launches. All kernels are graph-capturable, allocate nothing, use PDL (launch_dependents at the start, wait before
// reading anything produced in the same graph; every CTA waits before it exits). rows_cap = rows the graph was built
// for; padded rows cost nothing. pdl = launch with the programmatic-stream-serialization attribute.
//
// prep:   per row: q, k norm + rotation; K, V cells (BF16) at the row's position; index queries (only rows that
//         select); raw index key -> rwin; the group key when the row closes a group (members from TAIL or from
//         earlier window rows of its slot). KV-only form (qn == nullptr) for prompt reads that need no output.
// score:  per slot, batches of up to 8 rows: score[g] = sum_h ReLU(iq_h . KG[g]) for g < the row's groups (rows that
//         select only; no 1/sqrt(128), order-neutral, spec 03 5.2); also counts each row's scores by top byte.
// select: per selecting row, the budget groups with the highest score, ties to the lower group, ascending.
// attend: per (row, key/value head, chunk): scores, chunk maximum and sum, partial output (tensor cores).
// merge:  per (row, head): the chunk results merged in ascending chunk order, normalised, times sigmoid(gate) -> out.
// commit: per slot and layer: TAIL update from rwin. keep = 0 is a no-op.
// forward = prep, score, select, attend, merge.
//
// prompt: one prompt chunk (A16) of rows_cap rows of ONE slot (row r of every buffer = chunk row r; the slot's rows
//         come from L.slots as for a window). Writes the chunk's K, V cells and group keys, then every row's u with
//         the same bits the rows get one at a time. Scores and selection run in tiles of tile_rows rows: L.scores
//         and L.hist hold tile_rows rows (not rows_cap); sel, qn, iq, rwin and out hold rows_cap rows; part_o and
//         part_ml are not used. Commit the TAIL afterwards with commit() as for a window (keep = nrows).
cudaError_t prep(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t score(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t select(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t attend(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t merge(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t forward(const Layer& L, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t prompt(const Layer& L, int rows_cap, int tile_rows, cudaStream_t s, bool pdl = true);
cudaError_t commit(const Commit& C, cudaStream_t s, bool pdl = true);

// Scratch sizes in elements for rows_cap rows (max_groups = groups of the longest context, T / 4).
inline constexpr size_t scratch_qn(int rows) { return (size_t)rows * kHeads * kDim; }
inline constexpr size_t scratch_iq(int rows) { return (size_t)rows * kIdxHeads * kIdxDim; }
inline constexpr size_t scratch_part_o(int rows) { return (size_t)rows * kHeads * kMaxChunks * kDim; }
inline constexpr size_t scratch_part_ml(int rows) { return (size_t)rows * kHeads * kMaxChunks * 2; }
inline constexpr size_t scratch_rwin(int rows) { return (size_t)rows * kIdxDim; }
inline constexpr size_t scratch_hist(int rows) { return (size_t)rows * 256; }

}   // namespace fp4::qsa
