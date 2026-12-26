// screen3.cu - builds the approximate head's 3-bit screen (head2.h head2_screen3_build) from the BF16 lm_head at load:
// every 32 values of an id get the E4M3 scale with the least squared error, every value the nearest of +-.5, 1.5, 3, 6
// times it (README "Screen in 3 bits").
#include "src/kern/head/head2.h"
#include "src/gpu/chip.h"

#include <cuda_fp8.h>

#include <cstring>

namespace fp4::kern {
namespace {

constexpr int V = kHeadVocab, H = kHeadHidden;

__device__ __forceinline__ float e4(int b) { return __half2float(__half(__nv_cvt_fp8_to_halfraw(uint8_t(b), __NV_E4M3))); }
// The odd E2M1 code nearest to the magnitude a in units of the scale s (the larger on a tie): 1, 3, 5, 7 = .5, 1.5, 3, 6
__device__ __forceinline__ uint32_t code(float a, float s) {
    return 1u + 2u * ((a >= s) + (a >= 2.25f * s) + (a >= 4.5f * s));
}
__device__ __forceinline__ float mag(uint32_t c) { return c < 4u ? 0.5f * float(c) : c == 5u ? 3.f : 6.f; }

__global__ void amax_kernel(const uint16_t* w, size_t n, unsigned* out) {
    unsigned m = 0;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        m = max(m, unsigned(w[i] & 0x7FFFu));   // bf16 magnitudes order like their bits
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(out, m);
}

// The scale byte of 32 values: every E4M3 value from 0.3 to 1 times the one that fits the largest magnitude to 6, the
// least squared error, the lower byte on a tie.
__device__ __forceinline__ int scale_byte(const float (&x)[32], float scale2) {
    float top = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) top = fmaxf(top, fabsf(x[i]));
    const float t = top / (6.f * scale2);
    const int b1 = max(int(__nv_cvt_float_to_fp8(t, __NV_SATFINITE, __NV_E4M3)), 1);
    int best = b1;
    float least = INFINITY;
    for (int b = max(int(__nv_cvt_float_to_fp8(0.3f * t, __NV_SATFINITE, __NV_E4M3)), 1); b <= b1; ++b) {
        const float s = e4(b) * scale2;
        float err = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float a = fabsf(x[i]), d = a - mag(code(a, s)) * s;
            err = __fmaf_rn(d, d, err);
        }
        if (err < least) least = err, best = b;
    }
    return best;
}

// Thread = (tile, quad of 4 K steps, lane = 4 g + t). NVFP4's word p of a step (prod.h prod_nvfp4_layout) holds row
// g + 8 (p & 1), values 32 (p >> 1) + 8 t .. + 7; the codes are odd, so step 3's three free bits take the constant bits of
// steps 0-2 (prod_core.cuh code_words reads them back). The four lanes t of a g share a scale word.
__global__ void __launch_bounds__(256) build_kernel(const uint16_t* W, float scale2, uint8_t* codes, uint8_t* scales) {
    const size_t id = blockIdx.x * size_t(blockDim.x) + threadIdx.x, quad = id >> 5;
    if (quad >= size_t(V / 16) * (H / 256)) return;
    const int l = int(id & 31), g = l >> 2, t = l & 3;
    const size_t row = quad / (H / 256) * 16 + g;
    const int k0 = int(quad % (H / 256)) * 256;
    uint32_t k[4][4], sw[4];
    for (int j = 0; j < 4; ++j) {
        sw[j] = 0;
        for (int p = 0; p < 4; ++p) {
            const uint16_t* w = W + (row + (p & 1) * 8) * H + k0 + 64 * j + 32 * (p >> 1);
            float x[32];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint2 u = reinterpret_cast<const uint2*>(w)[i];
                x[4 * i] = __uint_as_float(u.x << 16), x[4 * i + 1] = __uint_as_float(u.x & 0xFFFF0000u);
                x[4 * i + 2] = __uint_as_float(u.y << 16), x[4 * i + 3] = __uint_as_float(u.y & 0xFFFF0000u);
            }
            const int b = scale_byte(x, scale2);
            const float s = e4(b) * scale2;
            uint32_t v = 0;
            for (int i = 0; i < 8; ++i) {
                const float a = x[8 * t + i];
                v |= (code(fabsf(a), s) | (a < 0.f ? 8u : 0u)) << (4 * i);
            }
            k[j][p] = v;
            sw[j] |= uint32_t(b) << (8 * ((p & 1) * 2 + (p >> 1)));   // {g blk 0, g blk 1, g+8 blk 0, g+8 blk 1}
        }
    }
    constexpr uint32_t L = 0x11111111u;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        auto u = [&](int p) { return (k[j][p] & ~L) | (k[3][p] >> (j + 1) & L); };
        reinterpret_cast<uint4*>(codes)[(quad * 3 + j) * 32 + l] = make_uint4(u(0), u(1), u(2), u(3));
    }
    if (t == 0) reinterpret_cast<uint4*>(scales)[quad * 8 + g] = make_uint4(sw[0], sw[1], sw[2], sw[3]);
}

}  // namespace

cudaError_t head2_screen3_build(const void* lm_head, void* out, cudaStream_t st, ProdMatrix* m) {
    if (!lm_head || !out || !m) return cudaErrorInvalidValue;
    const uint16_t* W = static_cast<const uint16_t*>(lm_head);
    unsigned *word = static_cast<unsigned*>(out), u = 0;   // the largest magnitude, before the codes are written there
    cudaError_t e;
    if ((e = cudaMemsetAsync(word, 0, 4, st)) != cudaSuccess) return e;
    amax_kernel<<<gpu::kSMs * 8, 256, 0, st>>>(W, size_t(V) * H, word);
    if ((e = cudaMemcpyAsync(&u, word, 4, cudaMemcpyDeviceToHost, st)) != cudaSuccess) return e;
    if ((e = cudaStreamSynchronize(st)) != cudaSuccess) return e;
    float a;
    u <<= 16;
    std::memcpy(&a, &u, 4);
    if (!(a > 0.f)) return cudaErrorInvalidValue;
    const float scale2 = a / (6.f * 448.f);   // the largest scale is E4M3's largest finite value
    uint8_t *c = static_cast<uint8_t*>(out), *s = c + kScreen3CodeBytes;
    build_kernel<<<V / 16 * (H / 256) / 8, 256, 0, st>>>(W, scale2, c, s);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    *m = ProdMatrix{WFmt::nvfp4, V, H, 1, c, s, scale2, 3};
    return cudaSuccess;
}

}  // namespace fp4::kern
