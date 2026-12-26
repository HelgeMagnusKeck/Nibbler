// rows.cu - the drafter's NVFP4 products for 9..128 activation rows (draft_prod_rows): every value has the bits of
// src/kern/prod's prod() for its row alone, but the f16 activation rows pass through shared memory once per CTA and
// K step, where prod() and the prod_rows tiles let every warp (tile) read them from L2 again: at 16..64 rows those
// reads, not the weights, bound the drafter's products and its candidate screen (README "Many-row products"). The
// kernels are src/kern/prod/rows_core.cuh's (the head's screen runs them too); this file picks the form.
#include "src/gpu/chip.h"
#include "src/kern/draft/draft.h"

#include "src/kern/prod/rows_core.cuh"
#include "src/kern/prod/tile_core.cuh"

#include <algorithm>
#include <cstdlib>

namespace fp4::kern {

int g_draft_rows_tree = -1;
int g_draft_rows_cl = -1;
int g_draft_screen_tiles = -1;

size_t draft_rows_part_bytes(const ProdMatrix& m, int ncap) {
    if (m.chains <= 1) return 0;
    const int groups = ((m.M >> 4) + rowscore::kWarps - 1) / rowscore::kWarps;
    return static_cast<size_t>(groups) * m.chains * rowscore::kWarps * ((ncap + 7) / 8) * 4 * 32 * 4;
}

cudaError_t draft_prod_rows(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                            const int* n_live, float* part, int* ctr, cudaStream_t st, bool pdl) {
    const int steps = m.K / 64;
    if (m.fmt != WFmt::nvfp4 || !m.w || !m.s || m.M % 16 || m.K % 256 || m.chains < 1 || m.chains > 8 ||
        steps % m.chains || (steps / m.chains) % 4 || !x16 || !y || ncap < 1 || ncap > kDraftRowsMax || ldx < m.K ||
        ldx % 8 || ldy < m.M)
        return cudaErrorInvalidValue;
    const rowscore::Args a{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, m.chains,
                           x16, ldx, y, ldy, ncap, n_live, part, ctr};
    if (m.code_bits != 4) {   // the hot screen (one chain, 2-bit codes) where draft_screen_rows does not run it
        if (m.code_bits != 2 || m.chains != 1) return cudaErrorInvalidValue;
        return rowscore::chains<2>(a, rowscore::StoreY{}, st, pdl);
    }
    // 33..64 rows of a 2- or 4-chain matrix (gate|up): all chains of a tile in one warp, the tree in registers
    // (README "Many-row products", lever 18); the one-chain form there wrote 12.6 MB of partial sums at 64 rows
    // and read them back.
    const bool tree = (m.chains == 2 || m.chains == 4) && ncap > 32 && ncap <= 64 &&
                      (g_draft_rows_tree < 0 ? true : g_draft_rows_tree > 0);
    if (tree) return rowscore::tree(a, rowscore::StoreY{}, st, pdl);
    // 8-chain matrices at 33..64 rows: 4 chains per CTA (the tree's lower levels in registers, a quarter of the CTAs and
    // of the partial sums; lever 18b) for the K = 2048 matrices of 2,048+ rows (o, q|k|v); kp, down and fc stay one chain
    const bool part4 = m.chains == 8 && ncap > 32 && ncap <= 64 &&
                       (g_draft_rows_cl < 0 ? m.K <= 2048 && m.M >= 2048 : g_draft_rows_cl > 0);
    if (part4) {
        if (!part || !ctr) return cudaErrorInvalidValue;
        return rowscore::partial(a, rowscore::StoreY{}, st, pdl);
    }
    if (m.chains > 1 && (!part || !ctr)) return cudaErrorInvalidValue;
    return rowscore::chains(a, rowscore::StoreY{}, st, pdl);
}

namespace {
// The gate of chunk c's script group, nullptr for the chunks every pass scans (group 0).
__device__ __forceinline__ const int* group_gate(const DraftGroups& gr, int c) {
    if (c < gr.end[0]) return nullptr;
    int g = 1;
    while (g < kDraftGroups - 1 && c >= gr.end[g]) ++g;
    return gr.gate + g;
}
// The selection's key of a screen value (hot_key in draft.cu): ascending keys for ascending floats, -0 below +0.
__device__ __forceinline__ uint32_t screen_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}
// The hot screen's epilogue (lever 18b): per row the largest key of the CTA's 128 ids (one chunk of the selection:
// shuffles over the 8 lanes of a column, then the 8 warps in shared memory) into ck[row][group] (the CTA owns its chunk:
// a plain store), and y as StoreY, but with `run` only where the chunk can still matter. run[row][32] holds running
// maxima: slot s the largest key so far of the chunks c = s mod 32 (atomicMax, from 0). Once no slot is 0, 32 distinct
// chunks have keys >= the smallest slot, so that value is a lower bound of kappa, the 32nd largest chunk key, and a
// chunk whose key is below it is never read by draft_hot_pick (it reads only chunks with keys >= kappa): its y is not
// written. Any value a slot held is the key of a finished chunk, so a stale read only lowers the bound.
// The chunks beyond script group 0 (DraftGroups) do not enter `run`: a row of another slot may not draw from them, and
// the bound has to hold for the chunks every row draws from. They may use it: more chunks only raise kappa.
struct ScreenKeys {
    uint32_t* ck;
    int ldc;
    uint32_t* run;   // null: write every y
    DraftGroups gr;
    __device__ __forceinline__ const int* late(int grp) const { return group_gate(gr, grp); }
    template <int NT>
    __device__ __forceinline__ void operator()(const rowscore::Args& a, int tile, bool has, int g, int t, int n,
                                               const float (&d)[NT][4]) const {
        __shared__ uint32_t red[rowscore::kWarps][NT * 8];
        __shared__ bool keep[NT * 8];
        const int warp = threadIdx.x >> 5, grp = tile >> 3;
        float y[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                y[nt][p] = d[nt][p] * a.scale2, y[nt][p + 2] = d[nt][p + 2] * a.scale2;
                uint32_t k = has ? max(screen_key(y[nt][p]), screen_key(y[nt][p + 2])) : 0u;
#pragma unroll
                for (int s = 4; s < 32; s <<= 1) k = max(k, __shfl_xor_sync(0xffffffffu, k, s));
                if (g == 0) red[warp][col] = k;
            }
        __syncthreads();
        const int col = threadIdx.x;
        if (col < n) {
            uint32_t k = red[0][col];
#pragma unroll
            for (int w = 1; w < rowscore::kWarps; ++w) k = max(k, red[w][col]);
            ck[static_cast<size_t>(col) * ldc + grp] = k;
            bool kp = true;
            if (run) {
                uint32_t* r = run + col * 32;
                if (grp < gr.end[0]) atomicMax(r + (grp & 31), k);
                uint32_t lb = 0xffffffffu;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const uint4 v = __ldcg(reinterpret_cast<const uint4*>(r) + q);
                    lb = min(lb, min(min(v.x, v.y), min(v.z, v.w)));
                }
                kp = k >= lb;
            }
            keep[col] = kp;
        }
        __syncthreads();
        if (!has) return;
        float* yt = a.y + tile * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                if (col < n && keep[col]) {
                    yt[static_cast<size_t>(col) * a.ldy] = y[nt][p];
                    yt[static_cast<size_t>(col) * a.ldy + 8] = y[nt][p + 2];
                }
            }
    }
};

// The same epilogue on src/kern/prod/tile_core.cuh's 128 x 128 tiles (lever 20h, above 64 rows): a job is one m-tile of
// 128 ids (one chunk) against all rows (BN 128 >= ncap), so the CTA holds the chunk's every value of every row. Per
// row the largest key over its 4 m16 tiles in registers, the 8 lanes of a column by shuffles, the 2 warps of a
// column in shared memory; then ck, run and the kept y as ScreenKeys. The tiles give prod()'s bits per row as the
// staged kernel does, y = sum * scale2 as both: the same keys and the same y. FMT: kNVFP4 or kNV2 (2-bit codes).
template <int FMT>
struct ScreenTile {
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    int M, K;
    const uint16_t* x;
    int ldx;
    float* y;
    int ldy;
    const int* n_live;
    int n;   // ncap until jobs()
    uint32_t* ck;
    int ldc;
    uint32_t* run;
    DraftGroups gr;
    unsigned live;   // jobs(): bit g = script group g has jobs
    static constexpr bool kTileOut = true;
    __device__ int jobs() {
        if (n_live) n = min(n, *n_live);
        if (n <= 0) return 0;
        int c = gr.end[0];
        live = 1u;
        for (int g = 1; g < kDraftGroups; ++g)
            if (gr.end[g] > gr.end[g - 1] && gr.gate[g] > 0) live |= 1u << g, c += gr.end[g] - gr.end[g - 1];
        return c;
    }
    __device__ tilecore::Job job(int i) const {   // the i-th chunk of the live groups
        int g = 0, b = 0;
        while (g < kDraftGroups - 1 && (!(live >> g & 1u) || i >= gr.end[g] - b)) {
            if (live >> g & 1u) i -= gr.end[g] - b;
            b = gr.end[g++];
        }
        return {(b + i) * 8, 0, 0};
    }
    __device__ bool m16_valid(const tilecore::Job&, int m16) const { return m16 * 16 < M; }
    __device__ prodcore::TileRef tile(const tilecore::Job&, int m16) const {
        return prodcore::tile_nv<prodcore::nv_bits(FMT)>(w, s, K, m16);
    }
    __device__ const uint16_t* xrow(const tilecore::Job&, int col) const {
        return col < n ? x + static_cast<size_t>(col) * ldx : nullptr;
    }
    // the n8 tiles past the live rows skip their mma (the engine's second call at 17..32 slots: 112 rows, few live)
    __device__ int ncols(const tilecore::Job&) const { return n; }
    template <class G>
    __device__ __forceinline__ void tile_out(const tilecore::Job& jb, int wm, int wn, int g, int t,
                                             const float (&cur)[G::kMI][G::kNI][4]) const {
        static_assert(G::BM == 128 && G::BN == 128, "one chunk of 128 ids against every row");
        constexpr int MI = G::kMI, NI = G::kNI, WM = G::kWM;
        __shared__ uint32_t red[WM][G::BN];
        __shared__ bool keep[G::BN];
        const int grp = jb.m16_0 >> 3;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t k = 0;
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
                    k = max(k, max(screen_key(cur[mi][ni][p] * scale2), screen_key(cur[mi][ni][p + 2] * scale2)));
#pragma unroll
                for (int s2 = 4; s2 < 32; s2 <<= 1) k = max(k, __shfl_xor_sync(0xffffffffu, k, s2));
                if (g == 0) red[wm][wn * NI * 8 + ni * 8 + 2 * t + p] = k;
            }
        __syncthreads();
        for (int col = threadIdx.x; col < G::BN; col += G::NT) {
            if (col >= n) continue;
            uint32_t k = red[0][col];
#pragma unroll
            for (int w2 = 1; w2 < WM; ++w2) k = max(k, red[w2][col]);
            ck[static_cast<size_t>(col) * ldc + grp] = k;
            bool kp = true;
            if (run) {
                uint32_t* r = run + col * 32;
                if (grp < gr.end[0]) atomicMax(r + (grp & 31), k);
                uint32_t lb = 0xffffffffu;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const uint4 v = __ldcg(reinterpret_cast<const uint4*>(r) + q);
                    lb = min(lb, min(min(v.x, v.y), min(v.z, v.w)));
                }
                kp = k >= lb;
            }
            keep[col] = kp;
        }
        __syncthreads();
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = wn * NI * 8 + ni * 8 + 2 * t + p;
                if (col >= n || !keep[col]) continue;
                float* yc = y + static_cast<size_t>(col) * ldy + (jb.m16_0 + wm * MI) * 16 + g;
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
                    yc[mi * 16] = cur[mi][ni][p] * scale2, yc[mi * 16 + 8] = cur[mi][ni][p + 2] * scale2;
            }
    }
};
template <int FMT>
cudaError_t screen_tiles(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap, const int* n_live,
                         uint32_t* ck, int ldc, cudaStream_t st, bool pdl, uint32_t* run, const DraftGroups& gr) {
    using G = tilecore::Cfg<FMT, 1, 2, 4, 4, 4, 3>;
    const ScreenTile<FMT> p{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, x16, ldx,
                            y, ldy, n_live, ncap, ck, ldc, run, gr, 1u};
    return tilecore::launch<G>(p, m.K, std::min(m.M / 128, gpu::kSMs), st, pdl);
}
}  // namespace

cudaError_t draft_screen_rows(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                              const int* n_live, uint32_t* ck, int ldc, cudaStream_t st, bool pdl, uint32_t* run,
                              const DraftGroups* groups) {
    if (m.fmt != WFmt::nvfp4 || (m.code_bits != 4 && m.code_bits != 2) || !m.w || !m.s || m.chains != 1 ||
        m.M % (16 * rowscore::kWarps) || m.K % 256 || !x16 || !y || !ck || ncap < 1 || ncap > kDraftRowsMax ||
        ldx < m.K || ldx % 8 || ldy < m.M || ldc < m.M / (16 * rowscore::kWarps))
        return cudaErrorInvalidValue;
    const DraftGroups gr = groups ? *groups : draft_one_group(m.M);
    if (gr.end[kDraftGroups - 1] != m.M / 128) return cudaErrorInvalidValue;
    // Above 64 rows (9..16 drafted slots: 112 rows) the 128 x 128 tiles with the keys in their epilogue (lever 20h):
    // kern_draft_tests rowspeed hotscreen, us per call with the running maxima, staged -> tiles: 112 rows 1,529-1,574
    // -> 1,228-1,279, 84 of 112 live 1,269 -> 1,120, 56 of 112 1,014 -> 931, 28 of 112 748 -> 791 (README "The hot
    // screen on tiles"). NIBBLER_SCREEN_EPI=0 (tests only, as g_draft_screen_tiles 0) keeps the staged rows.
    static const bool env_on = [] {
        const char* e = std::getenv("NIBBLER_SCREEN_EPI");
        return !(e && e[0] == '0');
    }();
    if (ncap > 64 && g_draft_screen_tiles != 0 && env_on)
        return m.code_bits == 2 ? screen_tiles<prodcore::kNV2>(m, x16, ldx, y, ldy, ncap, n_live, ck, ldc, st, pdl, run, gr)
                                : screen_tiles<prodcore::kNVFP4>(m, x16, ldx, y, ldy, ncap, n_live, ck, ldc, st, pdl, run, gr);
    const rowscore::Args a{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, 1,
                           x16, ldx, y, ldy, ncap, n_live, nullptr, nullptr};
    if (m.code_bits == 2) return rowscore::chains<2>(a, ScreenKeys{ck, ldc, run, gr}, st, pdl);
    return rowscore::chains(a, ScreenKeys{ck, ldc, run, gr}, st, pdl);
}

}  // namespace fp4::kern

// Bound probes (src/gpu/probe.h): this file's weight loads and product loops as family "rows" (probe builds only).
FP4_PROBE_FAMILY("rows")
