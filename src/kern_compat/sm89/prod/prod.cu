#include "src/gpu/chip.h"
// prod.cu - dense products on top of prod_core.cuh: one matrix, 1..32 contiguous activation rows, f32 output rows.
// The launch shapes here were chosen by the sweep of tests/kern/prod (README "Speed").
#include "src/kern/prod/prod.h"
#include "src/kern_compat/sm89/prod/prod_core.cuh"
#include "src/kern_compat/sm89/prod/rows_core.cuh"
#include "src/kern_compat/sm89/prod/tile_core.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>

namespace fp4::kern {
namespace {

using namespace prodcore;

template <int FMT, class XT>
struct Dense {
    static constexpr bool kStaticWeights = true;
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    int M, K;
    const XT* x;
    int ldx;
    float* y;
    int ldy;
    const int* n_live;
    int n;   // ncap until ready()

    __device__ void ready() {
        if (n_live) n = min(n, *n_live);
    }
    __device__ int items() const { return (M + 15) >> 4; }
    __device__ int ncols(int) const { return n; }
    __device__ TileRef tile(int i) const {
        if constexpr (FMT == kBF16) return tile_bf16(w, M, K, i);
        else return tile_nvfp4(w, s, K, i);
    }
    __device__ const XT* xrow(int, int col) const { return col < n ? x + static_cast<size_t>(col) * ldx : nullptr; }
    __device__ void store(int i, int col, int r, float a, float b) const {
        if (col >= n) return;
        if constexpr (FMT == kNVFP4) a *= scale2, b *= scale2;
        float* yc = y + static_cast<size_t>(col) * ldy;
        const int row = i * 16 + r;
        if (row < M) yc[row] = a;
        if (row + 8 < M) yc[row + 8] = b;
    }
};

// RB (rb_for): constant barrier ids, so the CTAs per SM are set by registers and threads, not by the 16 barriers a
// register id reserves (README "Barriers").
template <int FMT, int NT, int G, class XT, int RB>
__global__ void __launch_bounds__(256) dense_kernel(Dense<FMT, XT> p, int chains) {
    extern __shared__ float sm[];
    run<FMT, NT, G, XT, RB>(p, p.K, chains, sm);
}

template <int FMT, int NT, int G, class XT>
cudaError_t go(const ProdMatrix& m, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
               cudaStream_t st, bool pdl, const ProdLaunch& L) {
    Dense<FMT, XT> p{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K,
                     static_cast<const XT*>(x), ldx, y, ldy, n_live, ncap};
    const int warps = m.chains * L.groups, items = (m.M + 15) / 16;
    int grid = (items + L.groups - 1) / L.groups;
    if (L.ctas > 0 && grid > L.ctas) grid = L.ctas;
    return with_rb(m.chains, L.groups, L.sm == 1, [&](auto rb) {
        return launch(dense_kernel<FMT, NT, G, XT, decltype(rb)::value>, grid, 32 * warps,
                      smem_bytes(NT, m.chains, warps), st, pdl, p, m.chains);
    });
}

template <int FMT, int NT, class XT>
cudaError_t go_g(const ProdMatrix& m, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                 cudaStream_t st, bool pdl, const ProdLaunch& L) {
    if constexpr (FMT == kBF16) {
        if (L.G == 1) return go<FMT, NT, 1, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
        return go<FMT, NT, 2, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    } else {
        if (L.G == 4) return go<FMT, NT, 4, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
        return go<FMT, NT, 8, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    }
}

template <int FMT, class XT>
cudaError_t go_nt(const ProdMatrix& m, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                  cudaStream_t st, bool pdl, const ProdLaunch& L) {
    switch ((ncap + 7) / 8) {
    case 1: return go_g<FMT, 1, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    case 2: return go_g<FMT, 2, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    case 3: return go_g<FMT, 3, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    default: return go_g<FMT, 4, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, L);
    }
}

// ------------------------------------------------------- NVFP4, 1..32 rows, the activations staged once per CTA
// The bits of run<kNVFP4> (prod_core.cuh), the data moved differently. There a CTA holds the C chain warps of one
// tile, and every 16-row tile reads all n activation rows over the whole K from L1/L2 again: at 32 rows 4 KB of
// activations per 576 bytes of weights and scales (7x), so above 16 rows the L2 reads, not the weights, set the
// time (README "W4", 46-57 % of the memory rate). Here (README "W4 decode at 17-32 rows"):
// - A CTA holds W = 8 warps on 8 tiles of ONE chain c; the C CTAs of a tile group form a cluster (CTA c = chain c).
// - Persistent: cluster j takes the tile groups j, j + nclus, .. (nclus = the clusters resident at once); CTA c
//   stages its chain's whole f16 slice (n rows x S steps, swizzled, 4 cp.async groups) once, and its warps stream the
//   weights group after group with two units of 4 steps in registers (the next group's units load during the
//   chain sum). Activation bytes from L2: the slice once per CTA instead of once per tile.
// - Each warp computes chain c of its tile exactly as run() does (steps c S .. c S + S - 1 ascending, the same decoded
//   fragments, the same 4 mma per step, from 0). Per group: the partial sums into `part`, a cluster barrier, then CTA c
//   finishes values e = c, c + C, .. of every tile of the group from all C CTAs (distributed shared memory) in run()'s
//   pairwise tree, times weight_scale_2; a second barrier phase, whose wait comes only before the next group's partials
//   are written. No scratch, no atomics. 16-bit rows only; the slice and `part` must fit 99 KB (S <= 8 at 32 rows
//   with 48 KB, 2 CTAs per SM), else prod() keeps the loop.
namespace stg {
inline bool fits(const ProdMatrix&, int) { return false; }
inline cudaError_t run(const ProdMatrix&, const uint16_t*, int, float*, int, int, const int*, cudaStream_t, bool, int) {
    return cudaErrorNotSupported;
}
}  // namespace stg

bool valid(const ProdMatrix& m) {
    if (m.M <= 0 || m.K <= 0 || !m.w) return false;
    if (m.chains != 1 && m.chains != 2 && m.chains != 4 && m.chains != 8) return false;
    const int steps = m.K / 64;
    if (m.K % 64 || steps % m.chains) return false;
    if (m.fmt == WFmt::nvfp4) return m.s && m.M % 16 == 0 && m.K % 256 == 0 && (steps / m.chains) % 4 == 0;
    return true;
}


// ---------------------------------------------------------------------------------------------- many rows (tiles)

template <int FMT>
struct DenseTile {
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    int M, K;
    const uint16_t* x;
    int ldx;
    float* y;
    int ldy;
    const int* n_live;
    int n;                // ncap until jobs()
    int bm16, bn, mt, gm;   // m16 tiles per job, columns per job, m-tiles, m-tiles per raster group
    int ntn = 0;

    // Jobs in groups of gm m-tiles; inside a group the m-tile changes fastest, so the CTAs in flight share their
    // activation rows and the group's weight panel (<= ~6 MB) stays in L2 while the group sweeps the columns.
    __device__ int jobs() {
        if (n_live) n = min(n, *n_live);
        ntn = (n + bn - 1) / bn;
        return mt * ntn;
    }
    __device__ tilecore::Job job(int i) const {
        const int grp = i / (gm * ntn), m0 = grp * gm, gs = min(gm, mt - m0), l = i - grp * gm * ntn;
        return {(m0 + l % gs) * bm16, (l / gs) * bn, 0};
    }
    __device__ bool m16_valid(const tilecore::Job&, int m16) const { return m16 * 16 < M; }
    __device__ TileRef tile(const tilecore::Job&, int m16) const {
        if constexpr (FMT == kBF16) return tile_bf16(w, M, K, m16);
        else return tile_nvfp4(w, s, K, m16);
    }
    __device__ const uint16_t* xrow(const tilecore::Job&, int col) const {
        return col < n ? x + static_cast<size_t>(col) * ldx : nullptr;
    }
    __device__ void store(const tilecore::Job&, int m16, int col, int r, float a, float b) const {
        if (col >= n) return;
        if constexpr (FMT == kNVFP4) a *= scale2, b *= scale2;
        float* yc = y + static_cast<size_t>(col) * ldy;
        const int row = m16 * 16 + r;
        if (row < M) yc[row] = a;
        if (row + 8 < M) yc[row + 8] = b;
    }
};

// Behind a row gate (prod.h RowGate): one CTA per job, the activation-row block outermost; jobs() waits until the
// rows of the CTA's own job are published.
template <int FMT>
struct DenseTileG : DenseTile<FMT> {
    tilecore::Gate gate;
    __device__ int jobs() {
        const int blk = static_cast<int>(blockIdx.x) / this->mt;
        gate.wait(static_cast<unsigned>(min((blk + 1) * this->bn, this->n)));
        return DenseTile<FMT>::jobs();
    }
    __device__ tilecore::Job job(int i) const { return {(i % this->mt) * this->bm16, (i / this->mt) * this->bn, 0}; }
    __device__ void gate_exit() const { gate.exit(); }
};

using gpu::kSMs;

template <int FMT, int C, int WM, int WN, int MI, int NI, int ST>
cudaError_t gated_tiles(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                        cudaStream_t st, bool pdl, const RowGate& gate) {
    using G = tilecore::Cfg<FMT, C, WM, WN, MI, NI, ST>;
    const int mt = (m.M + G::BM - 1) / G::BM, ntn = (ncap + G::BN - 1) / G::BN;
    DenseTileG<FMT> p{{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, x, ldx,
                       y, ldy, n_live, ncap, G::M16, G::BN, mt, 1},
                      {gate.done, gate.nwords, gate.exits}};
    return tilecore::launch<G>(p, m.K, mt * ntn, st, pdl);
}

// The default shape of dense_tiles_c (below) behind the gate.
template <int FMT, int C>
cudaError_t gated_tiles_c(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap,
                          const int* n_live, cudaStream_t st, bool pdl, const RowGate& gate) {
    if (FMT == kBF16 && C <= 4 && m.M >= 4096 && ncap >= 1024)
        return gated_tiles<FMT, C, 2, 4, 4, 4, 3>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, gate);
    return gated_tiles<FMT, C, 2, 4, 2, 4, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, gate);
}

template <int FMT, int C, int WM, int WN, int ST>
cudaError_t dense_tiles(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                        cudaStream_t st, bool pdl) {
    using G = tilecore::Cfg<FMT, C, WM, WN, 2, 4, ST>;
    const int mt = (m.M + G::BM - 1) / G::BM, ntn = (ncap + G::BN - 1) / G::BN;
    const double panel = static_cast<double>(G::BM) * m.K * (FMT == kBF16 ? 2.0 : 0.5625);
    const int gm = std::max(1, std::min(mt, static_cast<int>(6.0e6 / panel)));
    DenseTile<FMT> p{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, x, ldx, y,
                     ldy, n_live, ncap, G::M16, G::BN, mt, gm};
    return tilecore::launch<G>(p, m.K, std::min(mt * ntn, kSMs), st, pdl);
}

template <int FMT, int C, int WM, int WN, int MI, int NI, int ST>
cudaError_t dense_tiles_x(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                          cudaStream_t st, bool pdl) {
    using G = tilecore::Cfg<FMT, C, WM, WN, MI, NI, ST>;
    const int mt = (m.M + G::BM - 1) / G::BM, ntn = (ncap + G::BN - 1) / G::BN;
    const double panel = static_cast<double>(G::BM) * m.K * (FMT == kBF16 ? 2.0 : 0.5625);
    const int gm = std::max(1, std::min(mt, static_cast<int>(6.0e6 / panel)));
    DenseTile<FMT> p{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, x, ldx, y,
                     ldy, n_live, ncap, G::M16, G::BN, mt, gm};
    return tilecore::launch<G>(p, m.K, std::min(mt * ntn, kSMs), st, pdl);
}

template <int FMT, int C>
cudaError_t dense_tiles_c(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap,
                          const int* n_live, cudaStream_t st, bool pdl, int shape) {
    // Default: 128 x 128 tiles (8 warps of 32 x 64, 3 stages) for large bf16 matrices of at most 4 chains and many
    // rows; M7, N = 1,024 / 4,096: GDN in 12352x2048 59 -> 64 / 63 -> 69 TFLOPS, 8192x2048 59 -> 64 / 61 -> 68.
    // Slower for 8 chains (register spills), small M and N <= 256 (fewer CTAs): those keep 64 x 128.
    if (shape == 0 && FMT == kBF16 && C <= 4 && m.M >= 4096 && ncap >= 1024) shape = 3;
    if (shape == 2) return dense_tiles<FMT, C, 4, 2, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl);
    if (shape == 3) return dense_tiles_x<FMT, C, 2, 4, 4, 4, 3>(m, x, ldx, y, ldy, ncap, n_live, st, pdl);
    return dense_tiles<FMT, C, 2, 4, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl);
}

template <int FMT>
cudaError_t dense_tiles_f(const ProdMatrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap,
                          const int* n_live, cudaStream_t st, bool pdl, int shape) {
    switch (m.chains) {
    case 1: return dense_tiles_c<FMT, 1>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, shape);
    case 2: return dense_tiles_c<FMT, 2>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, shape);
    case 4: return dense_tiles_c<FMT, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, shape);
    default: return dense_tiles_c<FMT, 8>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, shape);
    }
}

template <int FMT>
__global__ void __launch_bounds__(256) round_kernel(const float* x, int ldx, uint16_t* o, int ldo, int cols, int ncap,
                                                    const int* n_live) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int per = cols / 8;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < static_cast<size_t>(n) * per;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t r = i / per, c = (i - r * per) * 8;
        uint32_t w[4];
        prodcore::ldx8<FMT>(x + r * ldx + c, w);
        *reinterpret_cast<uint4*>(o + r * ldo + c) = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// h = f16(bf16(x)) per value (dense_w4, prod.h prod_round_rows_bh): f32 rows are rounded to bf16 first (RN), bf16 rows
// taken as they are; the bf16 value then to f16 (RN; exact for |v| in f16's normal range). In place for bf16 rows.
template <bool F32>
__global__ void __launch_bounds__(256) round_bh_kernel(const void* x, int ldx, uint16_t* o, int ldo, int cols, int ncap,
                                                       const int* n_live) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int per = cols / 8;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < static_cast<size_t>(n) * per;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t r = i / per, c = (i - r * per) * 8;
        float v[8];
        if constexpr (F32) {
            const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(x) + r * ldx + c);
            const float4 a = p[0], b = p[1];
            const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(__float2bfloat16_rn(f[j]));
        } else {
            const uint4 u = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(x) + r * ldx + c);
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[2 * j] = __uint_as_float(w[j] << 16);
                v[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
            }
        }
        uint32_t h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 p = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
            h[j] = *reinterpret_cast<const uint32_t*>(&p);
        }
        *reinterpret_cast<uint4*>(o + r * ldo + c) = make_uint4(h[0], h[1], h[2], h[3]);
    }
}

}  // namespace

cudaError_t prod_round_rows_bh(XFmt xf, const void* x, int ldx, uint16_t* x16, int ldx16, int cols, int ncap,
                               const int* n_live, cudaStream_t stream, bool pdl) {
    if (!x || !x16 || ncap < 1 || cols < 8 || cols % 8 || ldx < cols || ldx % 8 || ldx16 < cols || ldx16 % 8)
        return cudaErrorInvalidValue;
    const long long work = static_cast<long long>(ncap) * (cols / 8);
    const int grid = static_cast<int>(std::min<long long>((work + 255) / 256, 48 * 16));
    if (xf == XFmt::f32) return launch(round_bh_kernel<true>, grid, 256, 0, stream, pdl, x, ldx, x16, ldx16, cols, ncap, n_live);
    return launch(round_bh_kernel<false>, grid, 256, 0, stream, pdl, x, ldx, x16, ldx16, cols, ncap, n_live);
}

int prod_chains(WFmt fmt, int M, int K, int per_call) {
    const int steps = K / 64, min_steps = fmt == WFmt::nvfp4 ? 4 : 2;
    int maxc = 1;
    while (maxc < 8 && steps % (2 * maxc) == 0 && steps / (2 * maxc) >= min_steps &&
           (fmt != WFmt::nvfp4 || (steps / (2 * maxc)) % 4 == 0))
        maxc *= 2;
    const long long tiles = static_cast<long long>((M + 15) / 16) * per_call;
    int c = 1;
    while (c < maxc && tiles * c < 2048) c *= 2;
    return c;
}

ProdLaunch prod_default_launch(const ProdMatrix& m, int ncap) {
    // From the sweeps (README "Speed"): one tile per group and a grid of all tiles is within noise of the best
    // shape up to 8 rows; above, more groups per CTA share the activations in L1 (8192x2048 f32, n = 32: 69 -> 85 %).
    ProdLaunch L;
    const int S = m.K / 64 / m.chains;
    if (m.fmt == WFmt::bf16) L.G = S % 2 == 0 ? 2 : 1;
    else L.G = S % 8 == 0 ? 8 : 4;
    const int warps = ncap <= 8 ? 4 : 8;
    L.groups = m.chains >= warps ? 1 : warps / m.chains;
    L.ctas = 0;
    // CTAs per SM (kern_prod_tests occ, README "Barriers"): BF16 matrices above 4 MiB stream best alone on their SM
    // (several CTAs: 8192x2048 and 2048x4096 11-14 % slower up to 16 rows); smaller ones and NVFP4 (more work per
    // byte) gain from several (512x2048 +3-13 %, NVFP4 1024x2048 +46-78 %, 2048x512 +12-98 %), and above 16 rows
    // they do best with one group per CTA (2048x512 at 32 rows +17 %).
    const bool big = m.fmt == WFmt::bf16 && static_cast<long long>(m.M) * m.K * 2 > (4ll << 20);
    L.sm = big ? 1 : 2;
    if (!big && ncap > 16) L.groups = 1;
    // NVFP4 from 16 rows: the activations staged once per CTA (stg above; 16-bit rows only, prod() keeps the loop for
    // f32 rows). Matrices below 2,048 rows (k_proj, v_proj, the index q/k: 32-40 tiles) are faster on the loop.
    L.staged = m.fmt == WFmt::nvfp4 && ncap >= 16 && m.M >= 2048 && stg::fits(m, ncap) ? 1 : -1;
    return L;
}

cudaError_t prod(const ProdMatrix& m, XFmt xf, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                 cudaStream_t stream, bool pdl, ProdLaunch L) {
    if (!valid(m) || !x || !y || ncap < 1 || ncap > kMaxRows || ldx < m.K || ldy < m.M) return cudaErrorInvalidValue;
    const ProdLaunch D = prod_default_launch(m, ncap);
    if (L.G == 0) L.G = D.G;
    if (L.groups == 0) L.groups = D.groups;
    if (L.ctas == 0) L.ctas = D.ctas;
    if (L.sm == 0) L.sm = D.sm;
    if (L.staged == 0) L.staged = xf == XFmt::x16 ? D.staged : -1;
    const int S = m.K / 64 / m.chains;
    const bool gok = m.fmt == WFmt::bf16 ? (L.G == 1 || L.G == 2) : (L.G == 4 || L.G == 8);
    if (!gok || S % L.G || L.groups < 1 || m.chains * L.groups > kMaxWarps) return cudaErrorInvalidValue;
    if (L.staged > 0 && (m.fmt != WFmt::nvfp4 || xf != XFmt::x16)) return cudaErrorInvalidValue;
    if (L.staged > 0 && stg::fits(m, ncap))
        return stg::run(m, static_cast<const uint16_t*>(x), ldx, y, ldy, ncap, n_live, stream, pdl, L.ctas);
    if (m.fmt == WFmt::bf16)
        return xf == XFmt::f32 ? go_nt<kBF16, float>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl, L)
                               : go_nt<kBF16, uint16_t>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl, L);
    return xf == XFmt::f32 ? go_nt<kNVFP4, float>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl, L)
                           : go_nt<kNVFP4, uint16_t>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl, L);
}


cudaError_t prod_round_rows(WFmt fmt, const float* x, int ldx, uint16_t* x16, int ldx16, int cols, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl) {
    if (!x || !x16 || ncap < 1 || cols < 8 || cols % 8 || ldx < cols || ldx % 4 || ldx16 < cols || ldx16 % 8)
        return cudaErrorInvalidValue;
    const long long work = static_cast<long long>(ncap) * (cols / 8);
    const int grid = static_cast<int>(std::min<long long>((work + 255) / 256, 48 * 16));
    if (fmt == WFmt::bf16) return launch(round_kernel<kBF16>, grid, 256, 0, stream, pdl, x, ldx, x16, ldx16, cols, ncap, n_live);
    return launch(round_kernel<kNVFP4>, grid, 256, 0, stream, pdl, x, ldx, x16, ldx16, cols, ncap, n_live);
}

cudaError_t prod_rows_tiles(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl, ProdTileLaunch L) {
    if (!valid(m) || !x16 || !y || ncap < 1 || ldx < m.K || ldx % 8 || ldy < m.M) return cudaErrorInvalidValue;
    if (m.fmt == WFmt::bf16) return dense_tiles_f<kBF16>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, L.shape);
    return dense_tiles_f<kNVFP4>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, L.shape);
}

cudaError_t prod_rows_gated(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl, const RowGate& gate) {
    if (!valid(m) || !x16 || !y || ncap <= kMaxRows || ldx < m.K || ldx % 8 || ldy < m.M) return cudaErrorInvalidValue;
    if (!gate.done || !gate.exits || gate.nwords < 1) return cudaErrorInvalidValue;
    if (m.fmt == WFmt::nvfp4) switch (m.chains) {   // dense_w4's out_proj (the default NVFP4 tile shape, 64 x 128)
        case 1: return gated_tiles_c<kNVFP4, 1>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
        case 2: return gated_tiles_c<kNVFP4, 2>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
        case 4: return gated_tiles_c<kNVFP4, 4>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
        default: return gated_tiles_c<kNVFP4, 8>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
        }
    switch (m.chains) {
    case 1: return gated_tiles_c<kBF16, 1>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
    case 2: return gated_tiles_c<kBF16, 2>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
    case 4: return gated_tiles_c<kBF16, 4>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
    default: return gated_tiles_c<kBF16, 8>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, gate);
    }
}

cudaError_t prod_rows(const ProdMatrix& m, XFmt xf, const void* x, int ldx, float* y, int ldy, int ncap,
                      const int* n_live, cudaStream_t stream, bool pdl, uint16_t* x16_scratch) {
    if (ncap <= kMaxRows) return prod(m, xf, x, ldx, y, ldy, ncap, n_live, stream, pdl);
    if (!valid(m) || !x) return cudaErrorInvalidValue;
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    if (xf == XFmt::f32) {
        if (!x16_scratch) return cudaErrorInvalidValue;
        const cudaError_t e = prod_round_rows(m.fmt, static_cast<const float*>(x), ldx, x16_scratch, m.K, m.K, ncap,
                                              n_live, stream, pdl);
        if (e != cudaSuccess) return e;
        x16 = x16_scratch, ldx = m.K;
    }
    return prod_rows_tiles(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, {});
}

// ------------------------------------------------- NVFP4, 33..64 rows of the many-row decode windows (lever 20e)
namespace {
// The form per shape. kern_prod_tests midspeed (2026-12-23; the 64-row bucket, weights from DRAM, us per call at 40 /
// 64 live rows; README "33-64 rows"): the 4-chain matrices on rows_core's all-chains form (gdn in_proj 12352x2048
// tiles 116 / 122 -> 77 / 99, q 8192x2048 69 / 70 -> 54 / 70); the small 8-chain ones as prod() per 32-row slice (k
// and v 512x2048 23 / 23 -> 6.8 / 9.3, the index key 640x2048 23 / 23 -> 7.3 / 9.7: 4-5 tile groups give the tiles 8-10
// CTAs); o 2048x4096 one chain per CTA (45 / 45 -> 28 / 38). Unmeasured shapes keep the tiles.
int mid_default(const ProdMatrix& m) {
    if (m.chains == 4) return 2;
    if (m.chains == 8) return m.M < 2048 ? 5 : 4;
    return 1;
}
}  // namespace

size_t prod_rows_mid_part_bytes(const ProdMatrix& m, int ncap, int form) {
    if (form == 0) form = mid_default(m);
    if (m.chains <= 1 || (form != 3 && form != 4)) return 0;
    const int groups = ((m.M >> 4) + rowscore::kWarps - 1) / rowscore::kWarps;
    return static_cast<size_t>(groups) * (form == 3 ? m.chains / 4 : m.chains) * rowscore::kWarps * ((ncap + 7) / 8) *
           4 * 32 * 4;
}

int prod_rows_mid_counters(const ProdMatrix& m, int form) {
    if (form == 0) form = mid_default(m);
    if (m.chains <= 1 || (form != 3 && form != 4)) return 0;
    return ((m.M >> 4) + rowscore::kWarps - 1) / rowscore::kWarps;
}

cudaError_t prod_rows_mid(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                          const int* n_live, const int* slice_n, float* part, int* ctr, cudaStream_t stream, bool pdl,
                          int form) {
    if (!valid(m) || m.fmt != WFmt::nvfp4 || !x16 || !y || ncap <= kMaxRows || ncap > 2 * kMaxRows || ldx < m.K ||
        ldx % 8 || ldy < m.M)
        return cudaErrorInvalidValue;
    if (form == 0) form = mid_default(m);
    const rowscore::Args a{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, m.chains,
                           x16, ldx, y, ldy, ncap, n_live, part, ctr};
    switch (form) {
    case 1: return prod_rows_tiles(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, {});
    case 2:
        if (m.chains != 2 && m.chains != 4) return cudaErrorInvalidValue;
        return rowscore::tree(a, rowscore::StoreY{}, stream, pdl);
    case 3:
        if (m.chains != 8 || !part || !ctr) return cudaErrorInvalidValue;
        return rowscore::partial(a, rowscore::StoreY{}, stream, pdl);
    case 4:
        if (m.chains > 1 && (!part || !ctr)) return cudaErrorInvalidValue;
        return rowscore::chains(a, rowscore::StoreY{}, stream, pdl);
    case 5: {
        if (!slice_n) return cudaErrorInvalidValue;
        const cudaError_t e = prod(m, XFmt::x16, x16, ldx, y, ldy, kMaxRows, slice_n, stream, pdl);
        if (e != cudaSuccess) return e;
        return prod(m, XFmt::x16, x16 + static_cast<size_t>(kMaxRows) * ldx, ldx, y + static_cast<size_t>(kMaxRows) * ldy,
                    ldy, ncap - kMaxRows, slice_n + 1, stream, pdl);
    }
    default: return cudaErrorInvalidValue;
    }
}

}  // namespace fp4::kern

// Bound probes (src/gpu/probe.h): this file's weight loads and product loops as family "prod" (probe builds only).
FP4_PROBE_FAMILY("prod")
