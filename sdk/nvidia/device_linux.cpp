// device_linux.cpp - the Linux side of device.h: the memory the GPU allocates from and the launch thread's core.
//
// Two cases differ in where cudaMalloc takes memory from. Where the NVIDIA driver runs in this kernel beside a GPU that
// has no memory of its own, everything draws on the system's RAM (unified). In a WSL virtual machine the GPU is reached
// through /dev/dxg and its memory belongs to the Windows host: only pinned memory comes out of this kernel's RAM.
#include <fcntl.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <format>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include "sdk/nvidia/platform.h"

namespace nibbler::gpu {

namespace {

// A small /proc or /sys file, whole; empty when it cannot be read.
std::string read_small(const char* path) {
    std::string text;
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return text;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        text.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return text;
}

// A line of /proc/meminfo ("MemAvailable:   31018716 kB") in bytes; false when it is not there.
bool meminfo_bytes(std::string_view text, std::string_view key, uint64_t& bytes) {
    const size_t at = text.find(key);
    if (at == text.npos) return false;
    text.remove_prefix(at + key.size());
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
    uint64_t kib = 0;
    if (std::from_chars(text.data(), text.data() + text.size(), kib).ec != std::errc()) return false;
    bytes = kib * 1024;
    return true;
}

// MemAvailable is what the kernel can hand out without swapping: free pages and the page cache it would give back.
Result<platform::Pool> kernel_memory() {
    const std::string text = read_small("/proc/meminfo");
    platform::Pool p;
    p.unified = true;
    if (!meminfo_bytes(text, "MemTotal:", p.total) || !meminfo_bytes(text, "MemAvailable:", p.free))
        return fail("/proc/meminfo has no MemTotal and MemAvailable");
    if (p.free > p.total) p.free = p.total;
    return p;
}

bool under_wsl() { return ::access("/dev/dxg", F_OK) == 0; }

// Whether the GPU allocates from the kernel's RAM. Asks only for the device's properties: no context.
bool unified() {
    if (under_wsl()) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) return prop.integrated != 0;
    (void)cudaGetLastError();
    return false;
}

// A core's capacity as the kernel rates it, 1024 for the fastest kind. Without the file all cores are the same.
long cpu_capacity(int cpu) {
    const std::string text = read_small(std::format("/sys/devices/system/cpu/cpu{}/cpu_capacity", cpu).c_str());
    long v = 1024;
    std::from_chars(text.data(), text.data() + text.size(), v);
    return v;
}

}  // namespace

namespace platform {

Result<Pool> memory_pool() {
    if (unified()) return kernel_memory();
    // Under WSL this counts what Windows would give the process, lent system memory included, and not what other
    // programs use.
    size_t free = 0, total = 0;
    NIBBLER_CUDA(cudaMemGetInfo(&free, &total));
    return Pool{total, free, false};
}

Result<> read_share(DeviceInfo& d) {
    const auto pool = memory_pool();
    if (!pool) return std::unexpected(pool.error());
    d.share_bytes = pool->total, d.share_used = pool->total - pool->free, d.unified_memory = pool->unified;
    return {};
}

const char* share_source(const DeviceInfo& d) {
    return d.unified_memory ? "the system's memory, which the GPU uses too" : "the GPU's, as CUDA counts it";
}

Result<SystemMemory> read_memory() {
    const auto ram = kernel_memory();
    if (!ram) return std::unexpected(ram.error());
    SystemMemory m;
    m.ram_total = ram->total, m.ram_free = ram->free;
    if (unified()) {
        m.unified = true;
        m.share = m.ram_installed = ram->total;
        m.share_used = ram->total - ram->free;
        return m;
    }
    if (device().cc_major != 0) {
        size_t free = 0, total = 0;
        NIBBLER_CUDA(cudaMemGetInfo(&free, &total));
        m.share = total, m.share_used = total - free;
    } else {
        // No context yet, and none may be made here: start() must be the first to touch the device.
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) m.share = prop.totalGlobalMem;
        else (void)cudaGetLastError();
    }
    return m;
}

// Linux does not slow background processes down. Keeping the computer awake would take an inhibitor lock over D-Bus; a
// computer that is set to suspend when idle suspends under a running server.
void stay_fast() {}

// Nothing is known against a display that turns off under a working GPU here.
void keep_display(bool, int32_t) {}

void nap() { std::this_thread::sleep_for(std::chrono::microseconds(500)); }

}  // namespace platform

Result<MemoryCounters> process_memory() { return fail("Linux does not count a process's GPU memory"); }

Result<uint64_t> share_used() {
    const auto pool = platform::memory_pool();
    if (!pool) return std::unexpected(pool.error());
    return pool->total - pool->free;
}

namespace {
// The first pinned thread's cores before it was pinned, for its helpers.
cpu_set_t g_unpinned;
std::once_flag g_unpinned_once;
std::atomic<bool> g_have_unpinned{false};
}  // namespace

// Linux has only the hard form of affinity. A raised priority needs CAP_SYS_NICE or a raised RLIMIT_NICE; without them
// the thread keeps the one it has.
Result<int> pin_launch_thread(int preferred) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return fail("sched_getaffinity failed ({})", errno);
    std::call_once(g_unpinned_once, [&] {
        g_unpinned = allowed;
        g_have_unpinned.store(true, std::memory_order_release);
    });
    int pick = -1;
    long fastest = -1;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        const long capacity = cpu_capacity(c);
        if (capacity > fastest) fastest = capacity, pick = c;
        else if (capacity == fastest && c == preferred) pick = c;
    }
    if (pick < 0) return fail("no CPU found");
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(pick, &one);
    if (sched_setaffinity(0, sizeof one, &one) != 0) return fail("sched_setaffinity failed ({})", errno);
    (void)setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), -5);
    return pick;
}

void unpin_helper_thread() {
    if (g_have_unpinned.load(std::memory_order_acquire)) (void)sched_setaffinity(0, sizeof g_unpinned, &g_unpinned);
}

}  // namespace nibbler::gpu
