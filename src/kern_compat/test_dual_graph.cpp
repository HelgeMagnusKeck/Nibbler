#include "src/kern_compat/ops.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); return 1; } } while(0)

int main() {
    std::string err;
    const auto* ops89 = fp4::compat::load_plugin("./build/x86-plugins/libnibbler_kern_sm89.so", &err);
    if (!ops89) { std::fprintf(stderr, "load sm89: %s\n", err.c_str()); return 1; }

    const int dev0 = 1; // RTX 5060 Ti (sm_120a)
    const int dev1 = 0; // RTX 4060 (sm_89)
    const int M = 256, K = 2048;

    cudaStream_t s0, s1;
    cudaEvent_t ev01, ev10;
    CK(cudaSetDevice(dev0));
    CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev01, cudaEventDisableTiming));
    float *d0_x = nullptr, *d0_y = nullptr;
    CK(cudaMalloc(&d0_x, K * sizeof(float)));
    CK(cudaMalloc(&d0_y, M * sizeof(float)));

    CK(cudaSetDevice(dev1));
    CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev10, cudaEventDisableTiming));
    float *d1_x = nullptr, *d1_y = nullptr;
    uint16_t* d1_w = nullptr;
    CK(cudaMalloc(&d1_x, K * sizeof(float)));
    CK(cudaMalloc(&d1_y, M * sizeof(float)));
    CK(cudaMalloc(&d1_w, (size_t)M * K * sizeof(uint16_t)));

    // Fill x = 1.0 on GPU 1, w = BF16(1.0 = 0x3F80) on GPU 0 -> expected y[i] = 2048.0
    std::vector<float> hx(K, 1.0f);
    std::vector<uint16_t> hw((size_t)M * K, 0x3F80u);
    CK(cudaSetDevice(dev0));
    CK(cudaMemcpy(d0_x, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaSetDevice(dev1));
    CK(cudaMemcpy(d1_w, hw.data(), hw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    float *hop_x = nullptr, *hop_y = nullptr;
    CK(cudaHostAlloc(&hop_x, K * sizeof(float), cudaHostAllocPortable));
    CK(cudaHostAlloc(&hop_y, M * sizeof(float), cudaHostAllocPortable));

    fp4::kern::ProdMatrix pm{};
    pm.fmt = fp4::kern::WFmt::bf16;
    pm.M = M; pm.K = K; pm.chains = 8; pm.w = d1_w;

    // Capture SINGLE heterogeneous graph spanning GPU 1 (5060 Ti) -> host -> GPU 0 (4060 sm_89) -> host -> GPU 1!
    CK(cudaSetDevice(dev0));
    CK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
    CK(cudaMemcpyAsync(hop_x, d0_x, K * sizeof(float), cudaMemcpyDeviceToHost, s0));
    CK(cudaEventRecord(ev01, s0));

    CK(cudaSetDevice(dev1));
    CK(cudaStreamWaitEvent(s1, ev01, 0));
    CK(cudaMemcpyAsync(d1_x, hop_x, K * sizeof(float), cudaMemcpyHostToDevice, s1));
    CK(ops89->prod(pm, fp4::kern::XFmt::f32, d1_x, K, d1_y, M, 1, nullptr, s1, false, {}));
    CK(cudaMemcpyAsync(hop_y, d1_y, M * sizeof(float), cudaMemcpyDeviceToHost, s1));
    CK(cudaEventRecord(ev10, s1));

    CK(cudaSetDevice(dev0));
    CK(cudaStreamWaitEvent(s0, ev10, 0));
    CK(cudaMemcpyAsync(d0_y, hop_y, M * sizeof(float), cudaMemcpyHostToDevice, s0));

    cudaGraph_t g = nullptr;
    CK(cudaStreamEndCapture(s0, &g));
    cudaGraphExec_t exec = nullptr;
    CK(cudaGraphInstantiate(&exec, g, 0));

    // Warmup & verify
    CK(cudaGraphLaunch(exec, s0));
    CK(cudaStreamSynchronize(s0));
    std::vector<float> hy(M, 0.f);
    CK(cudaMemcpy(hy.data(), d0_y, M * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < M; ++i) if (hy[i] != 2048.0f) { ok = false; break; }
    std::printf("Single-graph cross-GPU (5060 Ti <-> 4060 sm_89) verify: %s (y[0]=%.1f, expected 2048.0)\n", ok ? "PASS" : "FAIL", hy[0]);

    // Time 1000 launches (includes 2 PCIe hops + sm_89 prod kernel!)
    const int iters = 1000;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(exec, s0));
    CK(cudaStreamSynchronize(s0));
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("Single-graph cross-GPU round-trip + sm_89 prod(256x2048): %.2f us/call\n", us);
    return ok ? 0 : 2;
}
