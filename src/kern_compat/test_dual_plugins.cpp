#include "src/kern_compat/ops.h"
#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    const char* p120 = argc > 1 ? argv[1] : "./libnibbler_kern_sm120_compat.so";
    const char* p89  = argc > 2 ? argv[2] : "./libnibbler_kern_sm89.so";

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::fprintf(stderr, "No CUDA devices\n");
        return 1;
    }
    for (int i = 0; i < ndev; ++i) {
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, i);
        size_t f = 0, t = 0;
        cudaSetDevice(i);
        cudaMemGetInfo(&f, &t);
        std::printf("GPU %d: %s (cc %d.%d, %d SMs, %.2f / %.2f GiB free)\n",
                    i, p.name, p.major, p.minor, p.multiProcessorCount,
                    f / (1024.0*1024.0*1024.0), t / (1024.0*1024.0*1024.0));
    }
    if (ndev >= 2) {
        int p01 = 0, p10 = 0;
        cudaDeviceCanAccessPeer(&p01, 0, 1);
        cudaDeviceCanAccessPeer(&p10, 1, 0);
        std::printf("P2P: 0->1=%d, 1->0=%d\n", p01, p10);
    }

    std::string err;
    const auto* ops120 = fp4::compat::load_plugin(p120, &err);
    if (!ops120) { std::fprintf(stderr, "FAIL load %s: %s\n", p120, err.c_str()); return 1; }
    std::printf("Loaded plugin: %s (cc %d)\n", ops120->name, ops120->target_cc);

    const auto* ops89 = fp4::compat::load_plugin(p89, &err);
    if (!ops89) { std::fprintf(stderr, "FAIL load %s: %s\n", p89, err.c_str()); return 1; }
    std::printf("Loaded plugin: %s (cc %d)\n", ops89->name, ops89->target_cc);

    // Verify setup() on BOTH GPUs in the SAME process!
    for (int i = 0; i < ndev; ++i) {
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, i);
        cudaSetDevice(i);
        const auto* ops = (p.major == 12) ? ops120 : ops89;
        cudaError_t e1 = ops->hc_setup();
        cudaError_t e2 = ops->ple_setup();
        std::printf("GPU %d (%s): hc_setup=%s, ple_setup=%s, hc_ws=%zu B\n",
                    i, ops->name, cudaGetErrorString(e1), cudaGetErrorString(e2), ops->hc_workspace_bytes());
        if (e1 != cudaSuccess || e2 != cudaSuccess) return 2;
    }
    std::printf("DUAL-PLUGIN CHECK PASSED ON ALL GPUS\n");
    return 0;
}
