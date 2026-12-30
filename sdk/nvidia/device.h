// device.h - an NVIDIA GPU and the process around it: starting the device, what it is, where memory landed, and the core of
// the thread that launches work. Host code only; sdk/nvidia/kernels.cuh has the device side.
//
// A kernel names these GPUs as its own (Kernel::gpu = &gpu::kNvidia); the SDK then starts the device before the kernel's
// open(). A test program calls start() itself. Each kernel file has its own copy of this code and of the CUDA runtime;
// all of them work in the one context that the first start() of the process made.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <string_view>

#include "sdk/api/kernel.h"

namespace nibbler::gpu {

// A CUDA status as a Result: "cudaMalloc(22.1 GiB): out of memory (2)".
Result<> check(cudaError_t status, std::string_view what);

// Returns the error of a CUDA call to the caller.
#define NIBBLER_CUDA(expr) NIBBLER_TRY(::nibbler::gpu::check((expr), #expr))

struct DeviceInfo {
    std::string name;
    int sms = 0;                                      // streaming multiprocessors
    int cc_major = 0, cc_minor = 0;                   // compute capability
    bool integrated = false;                          // shares its memory with the processor
    int driver_version = 0, runtime_version = 0;      // CUDA's: 1000 * major + 10 * minor
    int l2_bytes = 0;
    int priority_least = 0, priority_greatest = 0;    // of streams; a lower number is a higher priority
    size_t cuda_free = 0, cuda_total = 0;             // cudaMemGetInfo, with what the system lends the GPU
    // The memory cudaMalloc takes from first, and what all programs used of it at the start. Windows: the GPU's own
    // memory (on a computer with shared memory the GPU share). Linux: with unified memory the system's RAM, else what
    // cudaMemGetInfo says.
    uint64_t share_bytes = 0, share_used = 0;
    bool unified_memory = false;                      // Linux: the GPU allocates from the system's RAM
    uint32_t luid_low = 0;                            // Windows: the adapter, for the memory counters
    int32_t luid_high = 0;

    Device facts() const;                             // as kernel.h has them
};

// Whether a driver is there and new enough for this build's CUDA runtime. Makes no context.
Result<> check_driver();

// Starts device 0 for the process: the thread that waits for the GPU spins (0.1 us until it notices, instead of a
// median of 155 us), the context exists when it returns, and on Windows the computer stays awake and the process is not
// slowed down while it runs. Call it before any other CUDA call but check_driver(). Where another kernel file has
// started the device it is attach().
Result<DeviceInfo> start();

// Reads what the started device is. Fails when nobody in the process has started it.
Result<DeviceInfo> attach();

// The device start() or attach() found in this file; zeros before.
const DeviceInfo& device();

// The facts as lines for a log.
std::string describe(const DeviceInfo& info);

// This process's GPU memory as Windows counts it: `dedicated` in the GPU's own memory, `shared` in system memory, which
// includes all pinned memory. The only way to see where an allocation landed: past its own memory the GPU silently
// gets system memory, which it reads more slowly. Linux has no such counter: always an error there.
struct MemoryCounters {
    uint64_t dedicated = 0;
    uint64_t shared = 0;
};
Result<MemoryCounters> process_memory();

// What all programs use now of the memory cudaMalloc takes from (DeviceInfo::share_bytes).
Result<uint64_t> share_used();

// What this file's allocations hold, by their own count (arena.h, vmm.h, and what a kernel notes itself). CUDA's own
// memory, contexts and graphs, is not in it. Any thread.
struct Held {
    uint64_t device = 0;
    uint64_t pinned = 0;
};
void note_held(int64_t device_bytes, int64_t pinned_bytes);   // negative: given back
Held held();

// The computer's memory for a plan. Works before start() too, and makes no context.
struct SystemMemory {
    uint64_t share = 0;            // the memory cudaMalloc takes from first (DeviceInfo::share_bytes)
    uint64_t share_used = 0;       // by all programs. Under WSL without a context 0: not known there
    uint64_t shared_segment = 0;   // Windows: the system memory the GPU can map, which bounds what can be pinned; 0: no bound
    uint64_t shared_used = 0;      // of it, by all programs
    uint64_t ram_total = 0;        // what the system has (a GPU share is not part of it)
    uint64_t ram_free = 0;         // what it can hand out now
    uint64_t ram_installed = 0;    // the memory modules; 0: unknown
    bool unified = false;          // Linux: device and pinned memory both come out of ram_free
    uint64_t commit_free = 0;      // Windows: what all memory, the GPU's included, may still add up to (RAM and page
                                   // file, less what is promised); 0: no such bound
};
// `freed`: as Start::freed.
Result<SystemMemory> system_memory(const HeldMemory* freed = nullptr);

// The same memory once `freed` is given back. What is not known stays so, and no more is free than there is.
SystemMemory given_back(SystemMemory memory, const HeldMemory& freed);

// NVIDIA's GPUs for Kernel::gpu.
extern const Gpu kNvidia;

// Puts the calling thread on one of the fastest cores (`preferred` if it is one) and raises its priority: for the
// thread that launches GPU work and waits for it. Returns the core.
Result<int> pin_launch_thread(int preferred = 19);

// For a thread that a pinned launch thread started: lets it run on every core again. On Linux a new thread inherits
// the one core of its maker.
void unpin_helper_thread();

}  // namespace nibbler::gpu
