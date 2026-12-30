// arena.cpp - the device block, the pinned blocks and the placement check (arena.h).
#include "sdk/nvidia/arena.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <map>

#ifndef _WIN32
#include <sys/mman.h>

#include <cerrno>
#include <cstring>
#include <thread>
#endif

#include "sdk/nvidia/platform.h"

namespace nibbler::gpu {

namespace {
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

#ifndef _WIN32
// Faults in every page of [p, p + bytes) by writing one byte of it (the kernel hands out zeroed pages), on up to
// `threads` threads: one does about 2.4 GiB/s, 16 about 18. They leave the launch thread's one core first.
void fault_in(uint8_t* p, size_t bytes, int threads, size_t page) {
    const size_t min_share = 256ull << 20;   // smaller allocations are not worth a thread
    const int n = static_cast<int>(std::clamp<size_t>(bytes / min_share, 1, static_cast<size_t>(threads)));
    auto touch = [p, page](size_t a, size_t b) {
        for (size_t o = a; o < b; o += page) reinterpret_cast<volatile uint8_t*>(p)[o] = 0;
    };
    if (n == 1) {
        touch(0, bytes);
        return;
    }
    const size_t per = (bytes / n + page - 1) / page * page;
    std::vector<std::thread> t;
    t.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        t.emplace_back([touch](size_t a, size_t b) { unpin_helper_thread(), touch(a, b); },
                       std::min(bytes, per * static_cast<size_t>(i)), std::min(bytes, per * static_cast<size_t>(i + 1)));
    for (auto& x : t) x.join();
}
#endif
}  // namespace

Result<std::unique_ptr<Arena>> Arena::create(size_t device_capacity, bool commit_later) {
    std::unique_ptr<Arena> a(new Arena());
    const DeviceInfo& d = nibbler::gpu::device();
    if (d.share_bytes == 0) return fail("Arena::create before the GPU was started");
    const auto pool = platform::memory_pool();
    if (!pool) return std::unexpected(pool.error());
    // This catches only the hopeless case, another program in the way or too large a model: the display and the driver
    // keep some of the memory too. verify() is the proof.
    if (device_capacity > pool->free) {
        std::string advice = "Close the other programs that use the GPU and start again";
#ifdef _WIN32
        if (d.integrated) {
            // The share to ask for: the block and what the display and the driver keep, in steps of 8 GB.
            const int want_gb = static_cast<int>(std::ceil((device_capacity / kGiB + 2.5) / 8.0)) * 8;
            advice += std::format(", or set the GPU memory to at least {} GB (NVIDIA app > System > Advanced > GPU memory) "
                                  "and restart the computer",
                                  want_gb);
        }
#endif
        return fail("not enough GPU memory: the model needs {:.1f} GiB, but only {:.1f} GiB of {:.1f} GiB are free. {}",
                    device_capacity / kGiB, pool->free / kGiB, pool->total / kGiB, advice);
    }
#ifdef _WIN32
    const auto before = process_memory();
    if (!before) return std::unexpected(before.error());
    a->before_ = *before;
#else
    a->pool_used_before_ = pool->total - pool->free;
#endif
    if (device_capacity > 0) {
        NIBBLER_CUDA(cudaMalloc(&a->base_, device_capacity));
        a->capacity_ = device_capacity;
        // Commit every page now, so that the counters account for the whole block. The write runs on the GPU, the host
        // is free meanwhile.
        NIBBLER_CUDA(cudaMemset(a->base_, 0, device_capacity));
        if (commit_later) {
            NIBBLER_CUDA(cudaEventCreateWithFlags(&a->committed_, cudaEventDisableTiming));
            NIBBLER_CUDA(cudaEventRecord(a->committed_, nullptr));
        } else {
            NIBBLER_CUDA(cudaStreamSynchronize(nullptr));
        }
        note_held(static_cast<int64_t>(device_capacity), 0);
    }
    return a;
}

Result<double> Arena::settle() {
    if (!committed_) return 0.0;
    const auto t = std::chrono::steady_clock::now();
    const cudaError_t e = cudaEventSynchronize(committed_);
    cudaEventDestroy(committed_);
    committed_ = nullptr;
    NIBBLER_CUDA(e);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

Arena::~Arena() {
    (void)settle();   // a start that failed before the loader settled: the block's write ends before it is freed
#ifdef _WIN32
    for (const Allocation& x : allocations_)
        if (!x.device) cudaFreeHost(x.ptr), note_held(0, -static_cast<int64_t>(x.bytes));
#else
    for (const Allocation& x : allocations_) {
        if (x.device) continue;
        const auto r = std::ranges::find(registered_, x.ptr, &Registered::ptr);
        cudaHostUnregister(r->ptr);
        munmap(r->ptr, r->length);
        note_held(0, -static_cast<int64_t>(x.bytes));
    }
#endif
    if (base_) cudaFree(base_), note_held(-static_cast<int64_t>(capacity_), 0);
}

Result<DevSpan> Arena::device(size_t bytes, size_t align, std::string_view tag) {
    std::lock_guard lock(mutex_);
    if (align == 0 || (align & (align - 1))) return fail("Arena::device({}): alignment {} is not a power of two", tag, align);
    const size_t start = (used_ + align - 1) & ~(align - 1);
    if (start + bytes > capacity_)
        return fail("Arena::device({}): {} bytes do not fit, {} of {} used", tag, bytes, used_, capacity_);
    used_ = start + bytes;
    void* p = static_cast<char*>(base_) + start;
    allocations_.push_back({std::string(tag), true, p, bytes});
    return DevSpan{p, bytes};
}

Result<HostSpan> Arena::mapped(size_t bytes, std::string_view tag) {
    // Everything slow is outside the lock: pinning 19 GiB takes seconds, and device() must not wait for it.
#ifdef _WIN32
    void* host = nullptr;
    NIBBLER_TRY(check(cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable),
                      std::format("cudaHostAlloc({}, {:.3f} GiB)", tag, bytes / kGiB)));
    const auto undo = [&] { cudaFreeHost(host); };
#else
    // Memory whose pages several threads fault in, then pinned in one call: 20 GiB in under 2 s, where cudaHostAlloc,
    // which zeroes and pins page by page on one thread, takes 7 to 10.
    constexpr size_t kPage = 4096;
    const size_t length = (std::max<size_t>(bytes, 1) + kPage - 1) / kPage * kPage;
    void* host = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (host == MAP_FAILED) return fail("mmap({}, {:.3f} GiB): {}", tag, length / kGiB, std::strerror(errno));
    (void)madvise(host, length, MADV_DONTFORK);   // a child would get a copy of a pinned private page
    fault_in(static_cast<uint8_t*>(host), length, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)),
             kPage);
    if (auto r = check(cudaHostRegister(host, length, cudaHostRegisterMapped | cudaHostRegisterPortable),
                       std::format("cudaHostRegister({}, {:.3f} GiB)", tag, length / kGiB));
        !r) {
        munmap(host, length);
        return std::unexpected(r.error());
    }
    const auto undo = [&] { cudaHostUnregister(host), munmap(host, length); };
#endif
    void* dev = nullptr;
    if (auto r = check(cudaHostGetDevicePointer(&dev, host, 0), "cudaHostGetDevicePointer"); !r) {
        undo();
        return std::unexpected(r.error());
    }
    std::lock_guard lock(mutex_);
    allocations_.push_back({std::string(tag), false, host, bytes});
#ifndef _WIN32
    registered_.push_back({host, length});
#endif
    note_held(0, static_cast<int64_t>(bytes));
    return HostSpan{host, dev, bytes};
}

size_t Arena::mapped_total() const {
    std::lock_guard lock(mutex_);
    size_t sum = 0;
    for (const Allocation& x : allocations_)
        if (!x.device) sum += x.bytes;
    return sum;
}

std::vector<Allocation> Arena::allocations() const {
    std::lock_guard lock(mutex_);
    return allocations_;
}

std::string Arena::budget() const {
    std::lock_guard lock(mutex_);
    struct Line {
        size_t order;
        bool device;
        size_t pieces = 0;
        uint64_t bytes = 0;
    };
    std::map<std::string, Line> lines;
    for (size_t i = 0; i < allocations_.size(); ++i) {
        const Allocation& x = allocations_[i];
        auto [it, fresh] = lines.try_emplace(x.tag, Line{i, x.device});
        it->second.pieces++;
        it->second.bytes += x.bytes;
    }
    std::vector<std::pair<std::string, Line>> sorted(lines.begin(), lines.end());
    std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.second.order < b.second.order; });
    std::string out = std::format("  {:<34} {:>7} {:>8} {:>16} {:>9}\n", "allocation", "where", "pieces", "bytes", "GiB");
    uint64_t dev = 0, host = 0;
    for (auto& [tag, l] : sorted) {
        out += std::format("  {:<34} {:>7} {:>8} {:>16} {:>9.3f}\n", tag, l.device ? "device" : "mapped", l.pieces,
                           l.bytes, l.bytes / kGiB);
        (l.device ? dev : host) += l.bytes;
    }
    out += std::format("  {:<34} {:>7} {:>8} {:>16} {:>9.3f}   (block {:.3f} GiB, {:.3f} GiB unused)\n",
                       "total device", "", "", dev, dev / kGiB, capacity_ / kGiB, (capacity_ - used_) / kGiB);
    out += std::format("  {:<34} {:>7} {:>8} {:>16} {:>9.3f}\n", "total mapped", "", "", host, host / kGiB);
    return out;
}

Result<Placement> Arena::verify(uint64_t tolerance) const {
    Placement p;
#ifndef _WIN32
    // Nothing on Linux says where the block lies. The report gives what all programs use, as information.
    (void)tolerance;
    auto pool = platform::memory_pool();
    if (!pool) return std::unexpected(pool.error());
    p.device_bytes = capacity_;
    p.mapped_bytes = mapped_total();
    p.share_bytes = pool->total;
    p.used = pool->total - pool->free;
    p.checked = false;
    p.ok = true;
    p.report = std::format(
        "  device block {:.3f} GiB, pinned {:.3f} GiB: placement not checked, Linux has no counters for it\n"
        "  the GPU allocates from {:.2f} GiB, in use by all programs now {:.2f} GiB ({:+.3f} GiB since before the "
        "block)\n",
        p.device_bytes / kGiB, p.mapped_bytes / kGiB,
        p.share_bytes / kGiB, p.used / kGiB,
        (static_cast<double>(p.used) - static_cast<double>(pool_used_before_)) / kGiB);
    return p;
#else
    auto now = process_memory();
    if (!now) return std::unexpected(now.error());
    auto used = share_used();
    if (!used) return std::unexpected(used.error());
    p.device_bytes = capacity_;
    p.mapped_bytes = mapped_total();
    p.before = before_;
    p.now = *now;
    p.dedicated_growth = static_cast<int64_t>(now->dedicated) - static_cast<int64_t>(before_.dedicated);
    p.shared_growth = static_cast<int64_t>(now->shared) - static_cast<int64_t>(before_.shared);
    p.spilled_bytes = static_cast<int64_t>(p.device_bytes) - p.dedicated_growth;
    p.share_bytes = nibbler::gpu::device().share_bytes;
    p.used = *used;
    const int64_t tol = static_cast<int64_t>(tolerance);
    const bool device_in_share = p.spilled_bytes <= tol && p.dedicated_growth <= static_cast<int64_t>(p.device_bytes) + tol;
    const bool shared_only_mapped = p.shared_growth <= static_cast<int64_t>(p.mapped_bytes) + tol;
    p.ok = device_in_share && shared_only_mapped;
    p.report = std::format(
        "  device block {:.3f} GiB: dedicated grew {:+.3f} GiB ({} -> {} B), not in dedicated {:+.3f} GiB (bound "
        "{:.3f}) -> {}\n"
        "  mapped {:.3f} GiB: shared grew {:+.3f} GiB ({} -> {} B), bound mapped + {:.3f} -> {}\n"
        "  share {:.2f} GiB, used by all processes now {:.2f} GiB\n",
        p.device_bytes / kGiB, p.dedicated_growth / kGiB, before_.dedicated, now->dedicated, p.spilled_bytes / kGiB,
        tolerance / kGiB, device_in_share ? "ok" : "SPILLED", p.mapped_bytes / kGiB, p.shared_growth / kGiB,
        before_.shared, now->shared, tolerance / kGiB, shared_only_mapped ? "ok" : "TOO MUCH SHARED",
        p.share_bytes / kGiB, p.used / kGiB);
    return p;
#endif
}

}  // namespace nibbler::gpu
