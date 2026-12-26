#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "src/engine/kernels.h"
#include "src/kern/qsa/qsa.h"
#include "src/load/fragment.h"

namespace fp4::qsa { int get_layers_sm89(); }

namespace fp4::engine {
namespace {

constexpr int kH = 2048, kI = 512;
constexpr size_t kSrcCode = 3ull * kI * kH / 2, kSrcScale = 3ull * kI * kH / 16;
constexpr size_t kGuCode = 2ull * kI * kH / 2, kGuScale = 2ull * kI * kH / 16;
constexpr size_t kDnCode = 1ull * kI * kH / 2, kDnScale = 1ull * kI * kH / 16;

__device__ __forceinline__ uint32_t stacked_row(uint32_t rf) {
    const uint32_t i = rf >> 4, j = rf & 15;
    return j < 8 ? 8 * i + j : 512 + 8 * i + (j - 8);
}

__global__ void gu_codes_kernel(const uint8_t* src, uint8_t* dst, int experts) {
    const size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    const size_t per = 1024ull * 256;
    if (t >= per * experts) return;
    const uint32_t e = static_cast<uint32_t>(t / per), w = static_cast<uint32_t>(t % per);
    const uint32_t rf = w >> 8, cb = (w & 255) * 4;
    const uint32_t v = *reinterpret_cast<const uint32_t*>(src + e * kSrcCode + load::frag_code_word(stacked_row(rf), cb, kH));
    *reinterpret_cast<uint32_t*>(dst + e * kGuCode + load::frag_code_word(rf, cb, kH)) = v;
}

__global__ void gu_scales_kernel(const uint8_t* src, uint8_t* dst, int experts) {
    const size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    const size_t per = 1024ull * 128;
    if (t >= per * experts) return;
    const uint32_t e = static_cast<uint32_t>(t / per), w = static_cast<uint32_t>(t % per);
    const uint32_t rf = w >> 7, blk = w & 127;
    dst[e * kGuScale + load::frag_scale_byte(rf, blk, kH)] = src[e * kSrcScale + load::frag_scale_byte(stacked_row(rf), blk, kH)];
}

__global__ void copy_kernel(const int32_t* src, int32_t* dst, int words) {
    constexpr int kPer = 4096 / 256;
    const int i0 = blockIdx.x * 4096 + threadIdx.x;
    const volatile int32_t* s = src;
    int32_t v[kPer];
#pragma unroll
    for (int u = 0; u < kPer; ++u)
        if (i0 + 256 * u < words) v[u] = s[i0 + 256 * u];
#pragma unroll
    for (int u = 0; u < kPer; ++u)
        if (i0 + 256 * u < words) dst[i0 + 256 * u] = v[u];
}

template <class T>
__global__ void __launch_bounds__(256) tap_rows_kernel(const float* src, T* dst, int ldd, const int32_t* nrows,
                                                       int ncap, const int32_t* row_off, int dst_rows) {
    const int r = blockIdx.x;
    if (r >= (nrows ? min(ncap, *nrows) : ncap)) return;
    const int d = r + (row_off ? *row_off : 0);
    if (d < 0 || d >= dst_rows) return;
    const float4* s = reinterpret_cast<const float4*>(src + static_cast<size_t>(r) * 2048) + 2 * threadIdx.x;
    if constexpr (sizeof(T) == 4) {
        float4* o = reinterpret_cast<float4*>(dst + static_cast<size_t>(d) * ldd) + 2 * threadIdx.x;
        o[0] = s[0];
        o[1] = s[1];
    } else {
        const float4 a = s[0], b = s[1];
        auto h2 = [](float lo, float hi) {
            return uint32_t(__half_as_ushort(__float2half_rn(lo))) | uint32_t(__half_as_ushort(__float2half_rn(hi))) << 16;
        };
        *(reinterpret_cast<uint4*>(dst + static_cast<size_t>(d) * ldd) + threadIdx.x) =
            make_uint4(h2(a.x, a.y), h2(a.z, a.w), h2(b.x, b.y), h2(b.z, b.w));
    }
}

__global__ void __launch_bounds__(qsa::kIdxDim) snapshot_tail_kernel(const int32_t* snap, const int32_t* pos0p,
                                                                     const int32_t* state, const float* tail,
                                                                     const float* rwin, size_t rwin_stride, float* dst) {
    const int k = *snap;
    if (k <= 0) return;
    const int layer = blockIdx.x, d = threadIdx.x, pos0 = *pos0p, p = pos0 + k;
    const float* t = tail + static_cast<size_t>(*state) * qsa::kTailFloats + static_cast<size_t>(layer) * 4 * qsa::kIdxDim;
    const float* rw = rwin + static_cast<size_t>(layer) * rwin_stride;
    float* o = dst + static_cast<size_t>(layer) * 4 * qsa::kIdxDim;
    for (int e = 0; e < 4; ++e) {
        const int q = (p & ~3) + e;
        o[e * qsa::kIdxDim + d] = q >= pos0 && q < p ? rw[static_cast<size_t>(q - pos0) * qsa::kIdxDim + d]
                                                     : t[e * qsa::kIdxDim + d];
    }
}

}  // namespace

cudaError_t relayout_experts(uint8_t* codes, uint8_t* scales, int experts, uint8_t* tmp, cudaStream_t s) {
    const size_t code_bytes = kSrcCode * experts, scale_bytes = kSrcScale * experts;
    uint8_t* tc = tmp;
    uint8_t* ts = tmp + code_bytes;
    cudaError_t e;
    if ((e = cudaMemcpyAsync(tc, codes, code_bytes, cudaMemcpyDeviceToDevice, s)) != cudaSuccess) return e;
    if ((e = cudaMemcpyAsync(ts, scales, scale_bytes, cudaMemcpyDeviceToDevice, s)) != cudaSuccess) return e;
    const size_t nc = 1024ull * 256 * experts, ns = 1024ull * 128 * experts;
    gu_codes_kernel<<<static_cast<unsigned>((nc + 255) / 256), 256, 0, s>>>(tc, codes, experts);
    gu_scales_kernel<<<static_cast<unsigned>((ns + 255) / 256), 256, 0, s>>>(ts, scales, experts);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    if ((e = cudaMemcpy2DAsync(codes + kGuCode * experts, kDnCode, tc + kGuCode, kSrcCode, kDnCode, experts,
                               cudaMemcpyDeviceToDevice, s)) != cudaSuccess)
        return e;
    return cudaMemcpy2DAsync(scales + kGuScale * experts, kDnScale, ts + kGuScale, kSrcScale, kDnScale, experts,
                             cudaMemcpyDeviceToDevice, s);
}

cudaError_t interleave_shared(uint16_t* gate_up, uint8_t* tmp, cudaStream_t s) {
    constexpr size_t row = kH * 2, half = 512 * row;
    cudaError_t e;
    if ((e = cudaMemcpyAsync(tmp, gate_up, 2 * half, cudaMemcpyDeviceToDevice, s)) != cudaSuccess) return e;
    uint8_t* d = reinterpret_cast<uint8_t*>(gate_up);
    if ((e = cudaMemcpy2DAsync(d, 16 * row, tmp, 8 * row, 8 * row, 64, cudaMemcpyDeviceToDevice, s)) != cudaSuccess) return e;
    return cudaMemcpy2DAsync(d + 8 * row, 16 * row, tmp + half, 8 * row, 8 * row, 64, cudaMemcpyDeviceToDevice, s);
}

cudaError_t copy_words(const int32_t* src, int32_t* dst, int words, cudaStream_t s) {
    copy_kernel<<<(words + 4095) / 4096, 256, 0, s>>>(src, dst, words);
    return cudaGetLastError();
}

cudaError_t tap_rows(const float* src, float* dst, int ldd, const int32_t* nrows, int ncap, const int32_t* row_off,
                     int dst_rows, cudaStream_t s) {
    if (ncap < 1 || ldd % 4) return cudaErrorInvalidValue;
    tap_rows_kernel<float><<<ncap, 256, 0, s>>>(src, dst, ldd, nrows, ncap, row_off, dst_rows);
    return cudaGetLastError();
}

cudaError_t tap_rows(const float* src, uint16_t* dst, int ldd, const int32_t* nrows, int ncap, const int32_t* row_off,
                     int dst_rows, cudaStream_t s) {
    if (ncap < 1 || ldd % 8) return cudaErrorInvalidValue;
    tap_rows_kernel<uint16_t><<<ncap, 256, 0, s>>>(src, dst, ldd, nrows, ncap, row_off, dst_rows);
    return cudaGetLastError();
}

cudaError_t snapshot_tail(const int32_t* snap, const int32_t* pos0, const int32_t* state, const float* tail,
                          const float* rwin, size_t rwin_stride, float* dst, cudaStream_t s) {
    snapshot_tail_kernel<<<fp4::qsa::get_layers_sm89(), qsa::kIdxDim, 0, s>>>(snap, pos0, state, tail, rwin, rwin_stride, dst);
    return cudaGetLastError();
}

}  // namespace fp4::engine
