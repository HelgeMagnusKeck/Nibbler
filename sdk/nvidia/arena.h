// arena.h - the memory an engine keeps, allocated once when it starts: one block of device memory, taken first and
// handed out piece by piece, and pinned system memory the GPU reads directly (large tables, words the host and the GPU
// exchange). Past the GPU's own memory cudaMalloc silently hands out system memory, which the GPU reads more slowly, so
// verify() compares the system's counters with what was allocated.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/nvidia/device.h"

namespace nibbler::gpu {

// A piece of the GPU's memory.
struct DevSpan {
    void* ptr = nullptr;
    size_t bytes = 0;
};

// Pinned system memory: `host` for the processor, `dev` for the GPU. The two can differ, so each side keeps to its own.
struct HostSpan {
    void* host = nullptr;
    void* dev = nullptr;
    size_t bytes = 0;
};

struct Allocation {
    std::string tag;
    bool device = false;   // false: mapped host
    void* ptr = nullptr;
    size_t bytes = 0;
};

// What verify() found.
struct Placement {
    uint64_t device_bytes = 0;      // the device block (all of it, used or not)
    uint64_t mapped_bytes = 0;      // all mapped allocations
    MemoryCounters before;          // this process before the block was allocated
    MemoryCounters now;
    int64_t dedicated_growth = 0;   // now - before
    int64_t shared_growth = 0;
    int64_t spilled_bytes = 0;      // device bytes not found in dedicated memory (> 0 means spilled)
    uint64_t share_bytes = 0;       // DeviceInfo::share_bytes
    uint64_t used = 0;              // of it, by all programs now
    bool ok = false;
    std::string report;             // a few lines for the log
    bool checked = true;            // false: Linux has no counters to compare with; before, now and what follows
                                    // from them are 0, and ok is true
};

class Arena {
public:
    // Allocates the device block and writes it once, so that the system commits every page now and the counters show
    // where all of it lies. Fails if there is not enough room. `commit_later`: returns while the GPU still writes (one
    // second for 44 GiB), so the host can go on; nothing may touch the block on the GPU before settle().
    static Result<std::unique_ptr<Arena>> create(size_t device_capacity, bool commit_later = false);
    ~Arena();
    // Waits for create()'s write if it is still running. Returns the seconds it waited.
    Result<double> settle();
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    // A piece of the device block; `align` is a power of two, best 256 or more.
    Result<DevSpan> device(size_t bytes, size_t align, std::string_view tag);
    // A new block of pinned memory, zeroed. Any thread; may take seconds for many GiB.
    Result<HostSpan> mapped(size_t bytes, std::string_view tag);
    // Compares the system's counters with what was allocated: the GPU's own memory must have grown by the device block
    // (+- tolerance), the system memory it uses by no more than the pinned blocks (+ tolerance).
    Result<Placement> verify(uint64_t tolerance = 64ull << 20) const;

    size_t device_capacity() const noexcept { return capacity_; }
    size_t device_used() const noexcept { return used_; }
    size_t mapped_total() const;
    void* device_base() const noexcept { return base_; }
    std::vector<Allocation> allocations() const;   // a copy, in order of allocation

    // The budget as a table: one line per allocation tag (pieces with the same tag summed).
    std::string budget() const;

private:
    Arena() = default;
    void* base_ = nullptr;
    size_t capacity_ = 0;
    size_t used_ = 0;
    cudaEvent_t committed_ = nullptr;   // commit_later: after the block's memset, until settle()
    MemoryCounters before_;
#ifndef _WIN32
    uint64_t pool_used_before_ = 0;   // of the memory the GPU allocates from, by all programs, before the block
    struct Registered {
        void* ptr;
        size_t length;   // of the mapping (whole pages)
    };
    std::vector<Registered> registered_;   // the pinned blocks to unregister and unmap
#endif
    mutable std::mutex mutex_;
    std::vector<Allocation> allocations_;
};

}  // namespace nibbler::gpu
