// arena.h - every byte the engine keeps, allocated once at start-up (design F2, A9): one cudaMalloc block in the
// GPU share, taken first and handed out by a bump pointer, and pinned mapped Windows RAM (cudaHostAlloc Mapped) for
// what the GPU gathers rows from (n-gram table, embedding, codebooks) and for mailboxes. verify() reads Windows'
// counters to prove that the block landed in the share: past the share cudaMalloc silently spills (lab/memory 1).
// Never cudaHostRegister, never managed memory (lab/memory 2).
// Linux has no share and no counters that say where a block lies: the block and the mapped memory are allocated
// the same way, create() checks the room in the memory the GPU allocates from (gpu.h, DeviceInfo), and verify()
// says that the placement was not checked (Placement::checked).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/gpu/gpu.h"

namespace fp4::gpu {

struct DevSpan {
    void* ptr = nullptr;
    size_t bytes = 0;
};

// Mapped host memory: `host` for the CPU, `dev` for kernels (the same address here: unified addressing).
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
    uint64_t share_bytes = 0;       // size of the share (DXGI)
    uint64_t adapter_dedicated = 0; // all processes' dedicated usage now
    bool ok = false;
    std::string report;             // a few lines for the log
    // Linux: checked is false and ok true: no counter says where the block lies, and with unified memory there is
    // no share it could spill out of. before, now, the two growths and spilled_bytes stay 0; share_bytes is the
    // memory the GPU allocates from and adapter_dedicated what all programs use of it now.
    bool checked = true;            // false: the counters were not there to compare
};

class Arena {
public:
    // Allocates the device block (`device_capacity` bytes, one cudaMalloc) before anything else the caller
    // allocates, and writes it once (cudaMemset) so that Windows commits every page now: the counters then show
    // where all of it lives. Fails if the share has not enough room left for it (adapter counters).
    static Result<std::unique_ptr<Arena>> create(size_t device_capacity);
    ~Arena();
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    // A piece of the device block; `align` a power of two (>= 256 recommended). Start-up only.
    Result<DevSpan> device(size_t bytes, size_t align, std::string_view tag);
    // A new pinned mapped allocation (cudaHostAlloc Mapped | Portable). Thread-safe: the loader allocates the
    // 19 GiB n-gram table on a helper thread while it reads.
    Result<HostSpan> mapped(size_t bytes, std::string_view tag);

    // Compares Windows' counters with what was allocated: dedicated must have grown by the device block
    // (+- tolerance), shared by no more than the mapped allocations (+ tolerance).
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
    MemoryCounters before_;
#ifndef _WIN32
    uint64_t pool_used_before_ = 0;   // of the memory the GPU allocates from, all programs, before the block
#endif
    mutable std::mutex mutex_;
    std::vector<Allocation> allocations_;
};

}  // namespace fp4::gpu
