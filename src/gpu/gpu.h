// gpu.h - start-up of the one GPU and of the process around it: CUDA flags before the context exists, the
// machine checks, keep-awake, power-throttling opt-out, the launch thread's core, display-off/suspend gating, and
// Windows' per-process GPU memory counters (the only way to see where an allocation landed, docs/spec/15 2.2).
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "src/gpu/result.h"
#include "src/gpu/system_memory.h"

namespace fp4::gpu {

// A CUDA status as a Result: "cudaMalloc(22.1 GiB): out of memory".
Result<void> check(cudaError_t status, std::string_view what);

#define FP4_CUDA(expr) FP4_TRY(::fp4::gpu::check((expr), #expr))

struct StartOptions {
    bool spin_wait = true;      // cudaDeviceScheduleSpin: 0.1 us notice instead of a 155 us median (lab/graph 3)
    bool keep_awake = true;     // power request: system and display stay on while the process runs (S15 2.12)
    bool high_qos = true;       // opt the process out of power throttling (S15 2.10)
};

struct DeviceInfo {
    std::string name;
    int sms = 0, cc_major = 0, cc_minor = 0;
    int driver_version = 0, runtime_version = 0;
    int l2_bytes = 0;
    int priority_least = 0, priority_greatest = 0;   // stream priority range (lower number = higher priority)
    size_t cuda_free = 0, cuda_total = 0;             // cudaMemGetInfo: carve-out plus lent Windows RAM, not the share
    uint64_t share_bytes = 0;                         // DXGI DedicatedVideoMemory: the GPU share (carve-out)
    uint64_t share_used = 0;                          // all processes' Dedicated Usage of this adapter at start
    uint32_t luid_low = 0;
    int32_t luid_high = 0;
};

// Call once, first, before any other CUDA call of the process. Fails unless the device is the N1X this engine
// is built for (compute capability 12.1, integrated, can map host memory).
Result<DeviceInfo> start(const StartOptions& options = {});

// The device found by start(); zeros before it.
const DeviceInfo& device();

// One line per fact of start(), for logs.
std::string describe(const DeviceInfo& info);

// Windows' view of this process's GPU memory on the CUDA adapter (\GPU Process Memory(pid_N_luid_*)\...):
// dedicated = in the share (carve-out), shared = Windows RAM, which includes all pinned/mapped host memory.
struct MemoryCounters {
    uint64_t dedicated = 0;
    uint64_t shared = 0;
};
Result<MemoryCounters> process_memory();

// All processes' dedicated usage of the CUDA adapter (\GPU Adapter Memory(luid_*)\Dedicated Usage).
Result<uint64_t> adapter_dedicated_used();

// The machine's memory for the start's plan (src/engine/memplan.h): the share and the shared segment (DXGI), what
// all processes use of each (the adapter counters), the RAM Windows has and has free, the modules. Opens no CUDA
// context: after start() it reads CUDA's adapter, before it (Core::plan) the NVIDIA adapter with the largest share.
Result<SystemMemory> system_memory();

// Puts the calling thread on one fast core (Cortex-X925; by CPU set, the soft form of affinity) and raises it to
// THREAD_PRIORITY_HIGHEST (base priority 10, below the 11 that hurts the system; S15 2.10, checklist 5-6).
// `preferred_logical` is tried first; any X925 core otherwise. Returns the logical processor chosen.
Result<int> pin_launch_thread(int preferred_logical = 19);

// Display-off and suspend gating (S15 checklist 2): Windows calls back on display off/on/dim and on
// suspend/resume; gpu_allowed() is false from display-off or suspend until display-on or resume. The engine
// starts no new GPU work while it is false and lets running work end.
class PowerGate {
public:
    static Result<std::unique_ptr<PowerGate>> open();
    ~PowerGate();
    PowerGate(const PowerGate&) = delete;
    PowerGate& operator=(const PowerGate&) = delete;

    bool gpu_allowed() const noexcept { return display_on_.load(std::memory_order_acquire) && !suspended_.load(std::memory_order_acquire); }
    uint32_t changes() const noexcept { return changes_.load(std::memory_order_relaxed); }

private:
    PowerGate() = default;
    static unsigned long __stdcall on_display(void* context, unsigned long type, void* setting);
    static unsigned long __stdcall on_suspend(void* context, unsigned long type, void* setting);
    std::atomic<bool> display_on_{true};
    std::atomic<bool> suspended_{false};
    std::atomic<uint32_t> changes_{0};
    void* display_handle_ = nullptr;
    void* suspend_handle_ = nullptr;
    void* params_ = nullptr;   // DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS[2]
};

}  // namespace fp4::gpu
