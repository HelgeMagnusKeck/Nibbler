// nvidia_tests.cpp - the SDK's GPU helpers on a real GPU: what may be asked before the device is started, the launch
// thread's core, the arena, a captured graph of kernels that overlap, the wait for the done word and its time-out, and
// where the memory landed. About a second.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>
#include <vector>

#include <thread>

#ifdef _WIN32
#include <windows.h>
#include <powrprof.h>
#else
#include <sched.h>
#endif

#include "sdk/nvidia/arena.h"
#include "sdk/nvidia/device.h"
#include "sdk/nvidia/stream.h"
#include "sdk/nvidia/vmm.h"

namespace nibbler::test {
cudaError_t enqueue_chain(uint32_t* values, int kernels, const uint32_t* step, cudaStream_t stream);
cudaError_t enqueue_done(uint32_t* word, uint32_t value, cudaStream_t stream);
}  // namespace nibbler::test

using namespace nibbler;

namespace {

int g_failed = 0;
void check(bool ok, std::string_view what) {
    std::printf("%s %.*s\n", ok ? "ok    " : "FAILED", static_cast<int>(what.size()), what.data());
    if (!ok) ++g_failed;
}

#ifndef _WIN32
int cores() {
    cpu_set_t set;
    CPU_ZERO(&set);
    sched_getaffinity(0, sizeof set, &set);
    return CPU_COUNT(&set);
}
#endif

#ifdef _WIN32
// Whether any program keeps the display on, as Windows sees it.
bool display_kept() {
    ULONG state = 0;
    CallNtPowerInformation(SystemExecutionState, nullptr, 0, &state, sizeof state);
    return (state & ES_DISPLAY_REQUIRED) != 0;
}
// Waits until it is so, at most `ms`.
bool becomes(bool kept, int ms) {
    for (int t = 0; t < ms && display_kept() != kept; t += 10) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return display_kept() == kept;
}

void display() {
    const auto keep = gpu::kNvidia.keep_display;
    if (display_kept()) return (void)std::printf("       the display: not tested, another program keeps it on\n");
    keep(true, 0);
    if (!becomes(true, 1000)) return check(false, "the display is kept on (it must be on for this test)");
    check(true, "the display is kept on while there is work");
    keep(false, 1);
    check(!becomes(false, 500), "and a little longer");
    keep(true, 0);
    check(!becomes(false, 2500), "new work in that time keeps it on");
    keep(false, 1);
    check(becomes(false, 4000), "then it may turn off");
    keep(true, 0);
    check(becomes(true, 1000), "until the next work");
    keep(false, 0);
    check(becomes(false, 100), "and at once when the model is unloaded");
    keep(false, 0);
    keep(true, 0), keep(false, 0);
    check(becomes(false, 100), "also right after it was asked for");
}
#endif

Result<> run() {
    check(!gpu::attach().has_value(), "attach() fails while nobody has started the device");
    // A plan reads the computer's memory before the device is started, and start() must still be able to set how the
    // waiting thread waits.
    const auto before = gpu::system_memory();
    if (!before) return std::unexpected(before.error());
    const auto started = gpu::start();
    if (!started) return std::unexpected(started.error());
    std::printf("%s", gpu::describe(*started).c_str());
    unsigned flags = 0;
    check(cudaGetDeviceFlags(&flags) == cudaSuccess && (flags & cudaDeviceScheduleMask) == cudaDeviceScheduleSpin,
          "the waiting thread spins, also after system_memory()");
    const auto attached = gpu::attach();
    check(attached && attached->sms == started->sms && attached->name == started->name, "attach() finds the same device");
#ifdef _WIN32
    display();
#endif
    const auto memory = gpu::system_memory();
    if (!memory) return std::unexpected(memory.error());
    check(memory->share > 0 && memory->ram_total > 0 && memory->ram_free > 0 && memory->ram_free <= memory->ram_total,
          "system_memory() has the GPU's memory and the RAM");

#ifndef _WIN32
    const int all = cores();
#endif
    const auto core = gpu::pin_launch_thread();
    if (!core) return std::unexpected(core.error());
#ifndef _WIN32
    int inherited = 0, own = 0;
    std::thread([&] {
        inherited = cores();
        gpu::unpin_helper_thread();
        own = cores();
    }).join();
    check(inherited == 1 && own == all, "a helper thread of the launch thread gets all cores back");
#endif

    auto arena = gpu::Arena::create(64u << 20);
    if (!arena) return std::unexpected(arena.error());
    const auto values = (*arena)->device(64 * sizeof(uint32_t), 256, "values");
    const auto step = (*arena)->mapped(4096, "step");
    if (!values) return std::unexpected(values.error());
    if (!step) return std::unexpected(step.error());
    check(!(*arena)->device(128u << 20, 256, "too much").has_value(), "the arena refuses what does not fit");
    auto word = gpu::DoneWord::create(**arena);
    if (!word) return std::unexpected(word.error());
    auto stream = gpu::Stream::create(started->priority_greatest);
    if (!stream) return std::unexpected(stream.error());

    constexpr int kKernels = 32;
    const auto graph = gpu::Graph::capture(stream->get(), [&]() -> Result<> {
        NIBBLER_CUDA(test::enqueue_chain(static_cast<uint32_t*>(values->ptr), kKernels,
                                         static_cast<uint32_t*>(step->dev), stream->get()));
        return {};
    });
    if (!graph) return std::unexpected(graph.error());
    check(graph->nodes() == kKernels, "the graph has every kernel");

    std::vector<double> us;
    bool right = true;
    constexpr uint32_t kRounds = 300;
    for (uint32_t round = 1; round <= kRounds; ++round) {
        *static_cast<volatile uint32_t*>(step->host) = round * 7919;
        const auto t = std::chrono::steady_clock::now();
        NIBBLER_TRY(graph->launch(stream->get()));
        NIBBLER_CUDA(test::enqueue_done(word->device_ptr(), round, stream->get()));
        NIBBLER_TRY(word->wait(round, stream->get()));
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count());
        uint32_t got[kKernels];
        NIBBLER_CUDA(cudaMemcpy(got, values->ptr, sizeof got, cudaMemcpyDeviceToHost));
        uint32_t v = round * 7919;
        for (uint32_t k = 0; k < kKernels; ++k) {
            v = v * 2654435761u + k;
            right &= got[k] == v;
        }
    }
    check(right, "every kernel of the graph saw the value of the one before it");
    std::ranges::sort(us);
    std::printf("       from the launch until the host knows: median %.1f us, 99th percentile %.1f us\n", us[us.size() / 2],
                us[us.size() * 99 / 100]);
    check(!word->wait(kRounds + 1, stream->get(), 50).has_value(), "the wait for a round that never ends fails");

    const auto placement = (*arena)->verify();
    if (!placement) return std::unexpected(placement.error());
    std::printf("%s", placement->report.c_str());
    check(placement->ok, "the memory landed where it belongs");
    {
        const auto chunk = gpu::VirtualRange::granularity();
        if (!chunk) return std::unexpected(chunk.error());
        auto range = gpu::VirtualRange::reserve(4 * *chunk, *chunk);
        if (!range) return std::unexpected(range.error());
        gpu::VirtualRange& v = **range;
        const auto base = gpu::held().device;
        const auto holds = [&](size_t chunks) {
            return v.mapped_bytes() == chunks * *chunk && gpu::held().device - base == chunks * *chunk;
        };
        for (size_t c = 0; c < 3; ++c) NIBBLER_TRY(v.map(c));
        check(holds(3), "a range holds the chunks that are mapped");
        gpu::VirtualRange::fail_releases(1);
        check(!v.unmap(0).has_value() && !v.mapped(0) && holds(3), "memory the driver keeps stays counted");
        check(v.map(0).has_value() && holds(3), "the next call gives it back, and the chunk can be mapped again");
        uint32_t value = 0;
        NIBBLER_CUDA(cudaMemset(v.base(), 0x5a, *chunk));
        NIBBLER_CUDA(cudaMemcpy(&value, v.base() + *chunk - sizeof value, sizeof value, cudaMemcpyDeviceToHost));
        check(value == 0x5a5a5a5a, "and used");
        gpu::VirtualRange::fail_releases(3);   // chunk 0, then 0 again and 1
        check(!v.unmap(0).has_value() && !v.unmap(1).has_value() && holds(3), "two in a row");
        check(v.unmap(2).has_value() && holds(0), "and the third gives back all");
        range->reset();
        check(gpu::held().device == base, "nothing is left of the range");
    }
    const auto held = gpu::held();
    check(held.device >= 64u << 20 && held.pinned >= 4096, "held() counts the arena");
    arena->reset();
    check(gpu::held().device == 0 && gpu::held().pinned == 0, "and nothing once it is gone");
    return {};
}

}  // namespace

int main() {
    if (const auto r = run(); !r) check(false, r.error().message);
    std::printf(g_failed ? "%d checks FAILED\n" : "all checks passed\n", g_failed);
    return g_failed ? 1 : 0;
}
