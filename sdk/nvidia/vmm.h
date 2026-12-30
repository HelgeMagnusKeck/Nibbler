// vmm.h - device memory whose addresses are reserved once and backed chunk by chunk: a cache can have its whole range
// from the start and take memory only for the part in use. Kernels and captured graphs keep their addresses while chunks
// come and go. The driver's functions come through the CUDA runtime, so nothing more is linked.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "sdk/api/result.h"

namespace nibbler::gpu {

class VirtualRange {
public:
    // Reserves `bytes` of device addresses, rounded up to whole chunks of `chunk` bytes (a multiple of the device's
    // granularity, granularity()); nothing is mapped yet. Fails where the driver has no virtual memory management.
    static Result<std::unique_ptr<VirtualRange>> reserve(size_t bytes, size_t chunk);
    // The device's smallest chunk (2 MiB on the N1X).
    static Result<size_t> granularity();
    ~VirtualRange();   // unmaps every chunk and frees the range: nothing on the GPU may still use it
    VirtualRange(const VirtualRange&) = delete;
    VirtualRange& operator=(const VirtualRange&) = delete;

    uint8_t* base() const noexcept { return base_; }
    size_t chunk_bytes() const noexcept { return chunk_; }
    size_t chunks() const noexcept { return handles_.size(); }
    bool mapped(size_t c) const noexcept { return handles_[c] != 0; }
    // The memory it holds: the mapped chunks, and those the driver has not taken back yet (unmap).
    size_t mapped_bytes() const noexcept { return (mapped_ + unreleased_.size()) * chunk_; }
    // Creates chunk c's physical memory and maps it read-write for the GPU (nothing if it is mapped). A failure leaves
    // it unmapped; its sentence contains "out of memory" when that was the reason.
    Result<> map(size_t c);
    // Unmaps chunk c and gives its memory back (nothing if it is not mapped). No queued GPU work may still touch it.
    // Memory the driver does not take back stays counted, and every later map and unmap tries again.
    Result<> unmap(size_t c);

    // For tests: the next `n` releases fail.
    static void fail_releases(int n) noexcept;

private:
    VirtualRange() = default;
    void release_again();
    uint8_t* base_ = nullptr;
    size_t chunk_ = 0;
    size_t mapped_ = 0;
    std::vector<unsigned long long> handles_;   // CUmemGenericAllocationHandle per chunk, 0: not mapped
    std::vector<unsigned long long> unreleased_;   // those of unmapped chunks whose release failed
};

}  // namespace nibbler::gpu
