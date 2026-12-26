// convert.cu - the load-time conversion kernel. One launch per read block (4 MiB): every CTA walks the block's
// pieces and takes a grid-stride share of each, so a block with one 4 MiB piece and one with 40 small ones both use
// the whole GPU. Reads come from pinned mapped memory, writes go to the device block or to mapped memory.
#include "src/load/convert.h"
#include "src/load/fragment.h"

namespace fp4::load {

namespace {

constexpr int kThreads = 256;
constexpr int kBlocks = 96;   // 2 CTAs per SM: plenty for a copy that is bound by the pinned read

// As stored: the widest access both addresses allow (they are 4-aligned; co-aligned to 16 for most tensors).
template <class V>
__device__ void copy_words(uint8_t* dst, const uint8_t* src, uint32_t bytes, uint32_t tid, uint32_t nthreads) {
    const uint32_t n = bytes / sizeof(V);
    const V* s = reinterpret_cast<const V*>(src);
    V* d = reinterpret_cast<V*>(dst);
    for (uint32_t i = tid; i < n; i += nthreads) d[i] = s[i];
}

__device__ void copy_piece(uint8_t* dst, const uint8_t* src, uint32_t bytes, uint32_t tid, uint32_t nthreads) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(dst), b = reinterpret_cast<uintptr_t>(src);
    if (((a ^ b) & 15) == 0) {
        // head up to 16-byte alignment, body in 16-byte words, tail
        const uint32_t head = static_cast<uint32_t>((16 - (a & 15)) & 15) < bytes ? static_cast<uint32_t>((16 - (a & 15)) & 15) : bytes;
        copy_words<uint32_t>(dst, src, head, tid, nthreads);
        const uint32_t body = (bytes - head) & ~15u;
        copy_words<uint4>(dst + head, src + head, body, tid, nthreads);
        copy_words<uint32_t>(dst + head + body, src + head + body, bytes - head - body, tid, nthreads);
    } else if (((a ^ b) & 7) == 0) {
        const uint32_t head = (a & 7) ? (4u < bytes ? 4u : bytes) : 0u;
        copy_words<uint32_t>(dst, src, head, tid, nthreads);
        const uint32_t body = (bytes - head) & ~7u;
        copy_words<uint2>(dst + head, src + head, body, tid, nthreads);
        copy_words<uint32_t>(dst + head + body, src + head + body, bytes - head - body, tid, nthreads);
    } else {
        copy_words<uint32_t>(dst, src, bytes, tid, nthreads);
    }
}

__global__ void __launch_bounds__(kThreads) convert_kernel(const GpuPiece* __restrict__ pieces, uint32_t count,
                                                            const uint8_t* __restrict__ block) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x, nthreads = gridDim.x * blockDim.x;
    for (uint32_t p = 0; p < count; ++p) {
        const GpuPiece pc = pieces[p];
        uint8_t* dst = reinterpret_cast<uint8_t*>(pc.dst);
        const uint8_t* src = block + pc.src;
        if (pc.layout == kAsStored) {
            copy_piece(dst + pc.tofs, src, pc.bytes, tid, nthreads);
            continue;
        }
        const uint32_t K = pc.cols, words = pc.bytes / 4;
        if (pc.layout == kFp4Codes) {
            const uint32_t row_bytes = K / 2;
            for (uint32_t w = tid; w < words; w += nthreads) {
                const uint32_t v = reinterpret_cast<const uint32_t*>(src)[w];
                const uint64_t b = pc.tofs + 4ull * w;
                const uint32_t row = static_cast<uint32_t>(b / row_bytes), cb = static_cast<uint32_t>(b % row_bytes);
                *reinterpret_cast<uint32_t*>(dst + frag_code_word(row, cb, K)) = v;
            }
        } else if (pc.layout == kFp4Scales) {   // one word = the 4 block scales of one row and one step
            const uint32_t row_bytes = K / 16;
            for (uint32_t w = tid; w < words; w += nthreads) {
                const uint32_t v = reinterpret_cast<const uint32_t*>(src)[w];
                const uint64_t b = pc.tofs + 4ull * w;
                const uint32_t row = static_cast<uint32_t>(b / row_bytes), blk = static_cast<uint32_t>(b % row_bytes);
                // blocks 0 and 2 of the step go to entry lo = 0, blocks 1 and 3 to lo = 1 (fragment.h)
                *reinterpret_cast<uint16_t*>(dst + frag_scale_byte(row, blk, K)) =
                    static_cast<uint16_t>((v & 0xFF) | ((v >> 8) & 0xFF00));
                *reinterpret_cast<uint16_t*>(dst + frag_scale_byte(row, blk + 1, K)) =
                    static_cast<uint16_t>(((v >> 8) & 0xFF) | ((v >> 16) & 0xFF00));
            }
        }
    }
}

// 16 values of the n-gram table per thread, a row per 8 lanes: the scale, sign and set with the least squared error, then
// the nearest codes. In 5 bits two lanes share a scale byte and add their errors. The candidates come in a fixed order and
// the sums are taken in value order, so a table always converts to the same bytes.
template <int kBits>
__global__ void __launch_bounds__(kThreads) ngram_codes_kernel(const GpuPiece* __restrict__ pieces, uint32_t count,
                                                               const uint8_t* __restrict__ block,
                                                               const NgramSearch* __restrict__ q) {
    constexpr uint64_t kHead = kBits == 5 ? 4 : 8, kRow = kHead + 16 * kBits;   // ngram_scale_bytes, ngram_code_row_bytes
    constexpr bool kPair = kHead == 4;   // two lanes to a scale byte
    const uint32_t warps = gridDim.x * blockDim.x / 32, lane = threadIdx.x & 31, part = lane & 7;
    for (uint32_t p = 0; p < count; ++p) {
        const GpuPiece pc = pieces[p];
        if (pc.layout != kNgramCodes) continue;
        const uint32_t rows = pc.bytes / static_cast<uint32_t>(kNgramRowBytes);
        uint8_t* dst = reinterpret_cast<uint8_t*>(pc.dst) + pc.tofs / kNgramRowBytes * kRow;
        for (uint32_t w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; 4 * w < rows; w += warps) {
            const uint32_t row = 4 * w + (lane >> 3);
            uint32_t v[4] = {0u, 0u, 0u, 0u};   // lanes behind the last row go along (the shuffles need them) and store nothing
            if (row < rows) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(block + pc.src + kNgramRowBytes * row + 16 * part);
                v[0] = src[0], v[1] = src[1], v[2] = src[2], v[3] = src[3];
            }
            uint32_t mag = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) mag = max(mag, (v[i >> 2] >> (8 * (i & 3))) & 127u);
            if constexpr (kPair) mag = max(mag, __shfl_xor_sync(0xffffffffu, mag, 1));
            const uint32_t k0 = q->first[mag];
            float best = 3e38f;
            uint32_t sbyte = 0;
            for (uint32_t k = k0; k < k0 + kNgramTries; ++k) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};   // set 0, negated, set 1, negated
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float4 e = *reinterpret_cast<const float4*>(q->err[k][(v[i >> 2] >> (8 * (i & 3))) & 255u]);
                    d[0] += e.x, d[1] += e.y, d[2] += e.z, d[3] += e.w;
                }
#pragma unroll
                for (uint32_t c = 0; c < 4; ++c) {
                    if constexpr (kPair) d[c] += __shfl_xor_sync(0xffffffffu, d[c], 1);   // the same bits in both lanes
                    if (d[c] < best) best = d[c], sbyte = k | c << 6;
                }
            }
            const uint8_t* code = q->code[sbyte >> 7][sbyte & 63];
            const uint32_t flip = (sbyte & 64) << 1;
            uint32_t codes[2] = {0u, 0u}, fifth = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t c = code[((v[i >> 2] >> (8 * (i & 3))) & 255u) ^ flip];
                codes[i >> 3] |= (c & 15u) << (4 * (i & 7));
                fifth |= (c >> 4) << i;
            }
            const uint32_t at = kPair ? part >> 1 : part;   // its scale byte
            uint32_t head[2] = {at < 4 ? sbyte << (8 * at) : 0u, at < 4 ? 0u : sbyte << (8 * (at - 4))};
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) head[0] |= __shfl_xor_sync(0xffffffffu, head[0], o), head[1] |= __shfl_xor_sync(0xffffffffu, head[1], o);
            if (row < rows) {
                uint8_t* out = dst + kRow * row;
                if constexpr (kPair) {   // rows of 84 bytes: aligned to 4
                    if (part == 0) *reinterpret_cast<uint32_t*>(out) = head[0];
                    reinterpret_cast<uint32_t*>(out + kHead)[2 * part] = codes[0];
                    reinterpret_cast<uint32_t*>(out + kHead)[2 * part + 1] = codes[1];
                    reinterpret_cast<uint16_t*>(out + kHead + 64)[part] = static_cast<uint16_t>(fifth);
                } else {
                    if (part == 0) *reinterpret_cast<uint2*>(out) = make_uint2(head[0], head[1]);
                    reinterpret_cast<uint2*>(out + kHead)[part] = make_uint2(codes[0], codes[1]);
                }
            }
        }
    }
}

}  // namespace

cudaError_t enqueue_ngram_codes(int bits, const GpuPiece* pieces, uint32_t count, const uint8_t* block,
                                const NgramSearch* search, cudaStream_t stream) {
    if (bits == 5) ngram_codes_kernel<5><<<kBlocks, kThreads, 0, stream>>>(pieces, count, block, search);
    else ngram_codes_kernel<4><<<kBlocks, kThreads, 0, stream>>>(pieces, count, block, search);
    return cudaGetLastError();
}

cudaError_t enqueue_convert(const GpuPiece* pieces, uint32_t count, const uint8_t* block, cudaStream_t stream) {
    convert_kernel<<<kBlocks, kThreads, 0, stream>>>(pieces, count, block);
    return cudaGetLastError();
}

}  // namespace fp4::load
