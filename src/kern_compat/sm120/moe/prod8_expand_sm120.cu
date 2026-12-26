#include <algorithm>
#include "src/kern/prod/k8.h"
#include "src/kern/prod/k8_core.cuh"
#include "src/kern/prod/prod_core.cuh"

namespace fp4::kern {
namespace {
__global__ void __launch_bounds__(256) expand_kernel(const uint8_t* w, int M, int K, uint16_t* w16) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const size_t units = static_cast<size_t>(M) * K / 16;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < units;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int hi = static_cast<int>(i & 1), lane = static_cast<int>((i >> 1) & 31);
        const size_t ts = i >> 6;
        const int steps = K >> 6, s = static_cast<int>(ts % steps), tile = static_cast<int>(ts / steps);
        const int r = tile * 16 + (lane >> 2) + 8 * hi, c = s * 64 + (lane & 3) * 16;
        const uint4 v = *reinterpret_cast<const uint4*>(w + i * 16);
        uint32_t o[8];
        k8core::dec16(v, o);
        uint4* dst = reinterpret_cast<uint4*>(w16 + static_cast<size_t>(r) * K + c);
        dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
        dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    }
}
}
cudaError_t prod8_expand(const K8Matrix& m, uint16_t* w16, cudaStream_t stream, bool pdl) {
    if (!m.w || !w16 || m.M <= 0 || m.K <= 0 || m.M % 16 || m.K % 64) return cudaErrorInvalidValue;
    const size_t units = static_cast<size_t>(m.M) * m.K / 16;
    const int grid = static_cast<int>(std::min<size_t>((units + 255) / 256, 36 * 8));
    return prodcore::launch(expand_kernel, grid, 256, 0, stream, pdl, m.w, m.M, m.K, w16);
}
}
namespace fp4::kern {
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
}
