// gpu_basics.cpp - fp4_gpu's helpers on the real GPU: start-up checks, the launch thread's core, the power gate,
// the arena (small block + mapped), a captured graph of PDL kernels whose per-step input lives in mapped memory,
// and the spin wait on the done word. Checks every chain value against the CPU and prints the notice latency.
// Exit 0 = pass. About a second.
#include <algorithm>
#include <cstring>

#include "src/gpu/kernels.h"
#include "tests/load/common.h"

namespace fp4::test {
cudaError_t enqueue_chain(uint32_t* values, int kernels, const uint32_t* step, cudaStream_t stream);
}

using namespace fp4;

int main() {
    test::Checks ck;
    auto d = gpu::start();
    if (!d) return test::die(d.error());
    std::printf("%s", gpu::describe(*d).c_str());
    auto core = gpu::pin_launch_thread();
    if (!core) return test::die(core.error());
    std::printf("launch thread on logical processor %d\n", *core);
    auto gate = gpu::PowerGate::open();
    if (!gate) return test::die(gate.error());
    ck.expect((*gate)->gpu_allowed(), "power gate says no GPU work (display off or suspended?)");

    auto arena = gpu::Arena::create(64u << 20);
    if (!arena) return test::die(arena.error());
    auto values = (*arena)->device(64 * sizeof(uint32_t), 256, "test: chain values");
    auto step = (*arena)->mapped(4096, "test: per-step input");
    if (!values || !step) return test::die({"arena allocation failed"});
    auto done = gpu::DoneWord::create(**arena);
    auto stream = gpu::Stream::create(d->priority_greatest);
    if (!done || !stream) return test::die({"done word or stream failed"});
    ck.expect((*arena)->device(128u << 20, 256, "too big").has_value() == false, "arena accepted an overrun");

    constexpr int kKernels = 32;
    // The graph reads its per-step input from mapped memory (no node updates); each launch is followed by a done
    // kernel (PDL) that publishes the round's sequence number.
    uint32_t seq = 0;
    auto graph = gpu::Graph::capture(stream->get(), [&]() -> Result<void> {
        FP4_CUDA(test::enqueue_chain(static_cast<uint32_t*>(values->ptr), kKernels, static_cast<uint32_t*>(step->dev), stream->get()));
        return {};
    });
    if (!graph) return test::die(graph.error());
    std::printf("graph: %zu nodes\n", graph->nodes());

    std::vector<double> notice_us;
    bool chain_ok = true;
    for (int round = 1; round <= 300; ++round) {
        *static_cast<volatile uint32_t*>(step->host) = static_cast<uint32_t>(round * 7919);
        ++seq;
        const auto a = test::Clock::now();
        if (auto r = graph->launch(stream->get()); !r) return test::die(r.error());
        if (cudaError_t e = gpu::enqueue_done(stream->get(), done->device_ptr(), seq, true); e != cudaSuccess)
            return test::die({cudaGetErrorString(e)});
        if (auto r = done->wait(seq, stream->get(), 2000); !r) return test::die(r.error());
        notice_us.push_back(test::since(a) * 1e6);
        uint32_t got[kKernels];
        cudaMemcpy(got, values->ptr, sizeof got, cudaMemcpyDeviceToHost);
        uint32_t v = static_cast<uint32_t>(round * 7919);
        for (int k = 0; k < kKernels; ++k) {
            v = v * 2654435761u + static_cast<uint32_t>(k);
            chain_ok &= got[k] == v;
        }
    }
    ck.expect(chain_ok, "PDL chain values differ from the CPU");
    std::sort(notice_us.begin(), notice_us.end());
    std::printf("graph of %d PDL kernels + done kernel, launch -> host sees the done word: median %.1f us, p99 %.1f us\n",
                kKernels, notice_us[notice_us.size() / 2], notice_us[notice_us.size() * 99 / 100]);

    // the timeout path: a word that never comes
    auto r = done->wait(seq + 5, stream->get(), 50);
    ck.expect(!r.has_value(), "waiting for a word that never comes did not fail");
    if (!r) std::printf("timeout path: %s\n", r.error().message.c_str());

    auto p = (*arena)->verify();
    if (p) std::printf("placement of the 64 MiB test block:\n%s", p->report.c_str());
    ck.expect(p && p->ok, "64 MiB test block not in the share");
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}
