// device_linux.cpp - the Linux side of device.cpp and counters.cpp: the memory the GPU allocates from (unified
// memory on the DGX Spark, the host's GPU memory under WSL), the machine's memory for the start's plan, the launch
// thread's core, and the Windows facilities that have no Linux counterpart, each with the reason.
// Everything here runs once at start; nothing is on a hot path.
#include <dirent.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cerrno>
#include <charconv>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include "src/gpu/device_linux.h"

namespace fp4::gpu {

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

// One line of /proc/meminfo ("MemAvailable:   31018716 kB") in bytes; false when the line is not there.
bool meminfo_bytes(std::string_view text, std::string_view key, uint64_t& bytes) {
    for (size_t pos = 0; pos < text.size();) {
        size_t end = text.find('\n', pos);
        if (end == std::string_view::npos) end = text.size();
        std::string_view line = text.substr(pos, end - pos);
        pos = end + 1;
        if (!line.starts_with(key)) continue;
        line.remove_prefix(key.size());
        while (!line.empty() && line.front() == ' ') line.remove_prefix(1);
        uint64_t kib = 0;
        if (std::from_chars(line.data(), line.data() + line.size(), kib).ec != std::errc()) return false;
        bytes = kib * 1024;
        return true;
    }
    return false;
}

// A core's capacity as the kernel rates it (1024 = the fastest kind; the X925 cores of the GB10 against its A725
// cores). Where the file is missing all cores are the same kind: every one reads 1024.
long cpu_capacity(int cpu) {
    const std::string text = read_small(std::format("/sys/devices/system/cpu/cpu{}/cpu_capacity", cpu).c_str());
    long v = 1024;
    std::from_chars(text.data(), text.data() + text.size(), v);
    return v;
}

// The socket inodes of /proc/net/tcp or tcp6 that listen on `port`: lines "sl local rem st ... inode", the local
// address as hex "ADDR:PORT", state 0A for LISTEN.
void listening_inodes(const char* path, int port, std::vector<std::string>& inodes) {
    const std::string text = read_small(path);
    size_t pos = text.find('\n');   // the header
    while (pos != std::string::npos && pos + 1 < text.size()) {
        const size_t start = pos + 1;
        pos = text.find('\n', start);
        std::string_view line(text.data() + start, (pos == std::string::npos ? text.size() : pos) - start);
        std::string_view field[10];
        int n = 0;
        for (size_t i = 0; i < line.size() && n < 10;) {
            while (i < line.size() && line[i] == ' ') ++i;
            const size_t b = i;
            while (i < line.size() && line[i] != ' ') ++i;
            if (i > b) field[n++] = line.substr(b, i - b);
        }
        if (n < 10 || field[3] != "0A") continue;
        const size_t colon = field[1].rfind(':');
        int p = -1;
        if (colon == std::string_view::npos ||
            std::from_chars(field[1].data() + colon + 1, field[1].data() + field[1].size(), p, 16).ec != std::errc() ||
            p != port)
            continue;
        inodes.emplace_back(field[9]);
    }
}

// The process that holds one of these sockets ("socket:[inode]" among its /proc/<pid>/fd), 0 when none this user
// can look into does.
uint32_t socket_owner(const std::vector<std::string>& inodes) {
    DIR* proc = ::opendir("/proc");
    if (!proc) return 0;
    uint32_t owner = 0;
    while (owner == 0) {
        const dirent* e = ::readdir(proc);
        if (!e) break;
        uint32_t pid = 0;
        const std::string_view name(e->d_name);
        if (std::from_chars(name.data(), name.data() + name.size(), pid).ec != std::errc() || pid == 0) continue;
        const std::string fd_dir = std::format("/proc/{}/fd", pid);
        DIR* fds = ::opendir(fd_dir.c_str());
        if (!fds) continue;   // another user's process
        while (const dirent* f = ::readdir(fds)) {
            char link[64];
            const ssize_t len = ::readlinkat(::dirfd(fds), f->d_name, link, sizeof link);
            if (len <= 0) continue;
            const std::string_view target(link, static_cast<size_t>(len));
            if (!target.starts_with("socket:[") || !target.ends_with("]")) continue;
            const std::string_view inode = target.substr(8, target.size() - 9);
            for (const std::string& i : inodes)
                if (inode == i) owner = pid;
            if (owner) break;
        }
        ::closedir(fds);
    }
    ::closedir(proc);
    return owner;
}

}  // namespace

// ------------------------------------------------------------------------------------------ the GPU's memory

namespace detail {

Result<KernelMemory> kernel_memory() {
    const std::string text = read_small("/proc/meminfo");
    KernelMemory m;
    if (!meminfo_bytes(text, "MemTotal:", m.total) || !meminfo_bytes(text, "MemAvailable:", m.available))
        return fail("/proc/meminfo has no MemTotal and MemAvailable");
    if (m.available > m.total) m.available = m.total;
    return m;
}

bool unified_memory() { return ::access("/dev/dxg", F_OK) != 0; }

Result<Pool> memory_pool() {
    Pool p;
    if (unified_memory()) {
        auto km = kernel_memory();
        if (!km) return std::unexpected(km.error());
        p.total = km->total, p.free = km->available, p.unified = true;
        return p;
    }
    if (device().cc_major == 0)
        return fail("the GPU's memory cannot be read before gpu::start: it belongs to the host of this virtual machine");
    size_t free = 0, total = 0;
    FP4_CUDA(cudaMemGetInfo(&free, &total));
    p.total = total, p.free = free;
    return p;
}

Result<void> start_memory(DeviceInfo& d) {
    auto pool = memory_pool();
    if (!pool) return std::unexpected(pool.error());
    d.share_bytes = pool->total;
    d.share_used = pool->total - pool->free;
    d.unified_memory = pool->unified;
    return {};
}

const char* memory_source(bool unified) {
    return unified ? "unified memory: the RAM of /proc/meminfo, in use = MemTotal - MemAvailable"
                   : "not unified, /dev/dxg: the host's GPU memory as cudaMemGetInfo counts it for this process";
}

}  // namespace detail

// Linux counts a process's GPU memory only through NVML (what nvidia-smi shows), and NVML is not linked: the
// server's libraries are the CUDA runtime and nothing else of NVIDIA's. Neither /proc nor /sys has the figure.
Result<MemoryCounters> process_memory() {
    return fail("this process's GPU memory cannot be read on Linux (only NVML counts it, and NVML is not linked)");
}

// The server is found; its memory is not (see process_memory), so counted stays false and --plan counts it as used.
std::optional<ServerProcess> server_on_port(int port) {
    if (port <= 0 || port > 65535) return std::nullopt;
    std::vector<std::string> inodes;
    listening_inodes("/proc/net/tcp", port, inodes);
    listening_inodes("/proc/net/tcp6", port, inodes);
    if (inodes.empty()) return std::nullopt;
    const uint32_t pid = socket_owner(inodes);
    if (pid == 0 || pid == static_cast<uint32_t>(::getpid())) return std::nullopt;
    if (read_small(std::format("/proc/{}/comm", pid).c_str()) != "nibbler\n") return std::nullopt;
    ServerProcess sp;
    sp.pid = pid;
    return sp;
}

Result<uint64_t> adapter_dedicated_used() {
    auto pool = detail::memory_pool();
    if (!pool) return std::unexpected(pool.error());
    return pool->total - pool->free;
}

Result<SystemMemory> system_memory() {
    auto km = detail::kernel_memory();
    if (!km) return std::unexpected(km.error());
    SystemMemory m;
    m.ram_total = km->total, m.ram_free = km->available;
    if (detail::unified_memory()) {
        m.unified = true;
        m.share = m.ram_installed = km->total;
        m.share_used = km->total - km->available;
        return m;
    }
    if (device().cc_major != 0) {
        size_t free = 0, total = 0;
        FP4_CUDA(cudaMemGetInfo(&free, &total));
        m.share = total, m.share_used = total - free;
    } else {
        // No context yet (Core::plan), and none may be made here: start() must still find the device untouched to
        // set its flags. The device's size needs no context; what is in use of it stays unknown (0).
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) m.share = prop.totalGlobalMem;
        else (void)cudaGetLastError();
    }
    return m;
}

// ------------------------------------------------------------------------- what Windows needs and Linux does not
//
// keep_awake (StartOptions): the Windows power request keeps the laptop from standby while the GPU works. The
// Linux counterpart is an inhibitor lock of systemd-logind, taken over D-Bus; the server links no D-Bus library and
// does not start programs for it. Nothing is done: a machine set to suspend when idle will suspend under a running
// server. (Whether DGX OS suspends an idle Spark by itself was not checked: there was no Spark to check on.)
//
// high_qos (StartOptions): Windows slows background processes down (power throttling) and coarsens their timers
// unless they opt out. Linux has no such throttling to opt out of, and its timers are fine-grained for every
// process (50 us slack by default), so there is nothing to ask for.
//
// PowerGate: on the laptop Windows crashed (0x19C) when it entered standby or switched the display off under a
// working GPU, so the engine stops starting GPU work on those two notices. On Linux the kernel freezes every
// process before it suspends and the NVIDIA driver saves and restores the GPU around it; a display going off does
// not touch a compute context. The notices themselves come from systemd-logind over D-Bus (see keep_awake). The
// gate is therefore always open.

Result<std::unique_ptr<PowerGate>> PowerGate::open() { return std::unique_ptr<PowerGate>(new PowerGate()); }

PowerGate::~PowerGate() = default;

// --------------------------------------------------------------------------------------- the launch thread

// The fast cores are those the kernel rates highest (cpu_capacity). Among them `preferred_logical` if it is one,
// else the first. Linux has only the hard form of affinity: the thread never runs elsewhere, also when another
// thread is given the same core. The priority: nice -5 for this thread alone (Linux takes a thread id here), which
// a process may ask for only with CAP_SYS_NICE or a raised RLIMIT_NICE; without them the call fails and the thread
// keeps its priority, which is not an error. Not measured on Linux: under WSL the cores are virtual ones that
// Windows moves about, so a core chosen here says nothing about the DGX Spark.
Result<int> pin_launch_thread(int preferred_logical) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return fail("sched_getaffinity failed ({})", errno);
    int pick = -1;
    long fastest = -1;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        const long capacity = cpu_capacity(c);
        if (capacity > fastest) fastest = capacity, pick = c;
        else if (capacity == fastest && c == preferred_logical) pick = c;
    }
    if (pick < 0) return fail("no CPU found");
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(pick, &one);
    if (sched_setaffinity(0, sizeof one, &one) != 0) return fail("sched_setaffinity failed ({})", errno);
    (void)setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), -5);
    return pick;
}

}  // namespace fp4::gpu
