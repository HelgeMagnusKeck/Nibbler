// device.cpp - starting the device and reading its facts (device.h). What the systems do differently is in
// device_windows.cpp and device_linux.cpp.
#include "sdk/nvidia/device.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>

#include "sdk/nvidia/platform.h"

namespace nibbler::gpu {

namespace {

DeviceInfo g_device;
std::atomic<int64_t> g_held_device{0}, g_held_pinned{0};

std::unexpected<Error> too_old(int driver, int runtime) {
    return fail("the NVIDIA driver is too old: it runs CUDA {}.{}, this build needs CUDA {}.{}. Install a driver for CUDA "
                "{}.{} or newer, then start again",
                driver / 1000, driver % 1000 / 10, runtime / 1000, runtime % 1000 / 10, runtime / 1000,
                runtime % 1000 / 10);
}

std::unexpected<Error> no_gpu() {
#ifdef _WIN32
    return fail("no NVIDIA GPU was found");
#else
    // After some faults the driver hides the GPU from CUDA until it is reset.
    return fail("no NVIDIA GPU was found. If this computer has one, it may need a reset after a fault: nvidia-smi then "
                "says \"GPU requires reset\", and a reboot clears it");
#endif
}

// The device's facts, with a context there or made by the first call that needs one.
Result<DeviceInfo> read() {
    DeviceInfo d;
    cudaDeviceProp prop{};
    NIBBLER_CUDA(cudaGetDeviceProperties(&prop, 0));
    d.name = prop.name;
    int integrated = 0;
    NIBBLER_CUDA(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, 0));
    NIBBLER_CUDA(cudaDeviceGetAttribute(&d.cc_major, cudaDevAttrComputeCapabilityMajor, 0));
    NIBBLER_CUDA(cudaDeviceGetAttribute(&d.cc_minor, cudaDevAttrComputeCapabilityMinor, 0));
    NIBBLER_CUDA(cudaDeviceGetAttribute(&d.l2_bytes, cudaDevAttrL2CacheSize, 0));
    NIBBLER_CUDA(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0));
    d.integrated = integrated != 0;
    NIBBLER_CUDA(cudaDriverGetVersion(&d.driver_version));
    NIBBLER_CUDA(cudaRuntimeGetVersion(&d.runtime_version));
    NIBBLER_CUDA(cudaMemGetInfo(&d.cuda_free, &d.cuda_total));
    NIBBLER_CUDA(cudaDeviceGetStreamPriorityRange(&d.priority_least, &d.priority_greatest));
    std::memcpy(&d.luid_low, prop.luid, 4);
    std::memcpy(&d.luid_high, prop.luid + 4, 4);
    g_device = d;   // the platform's readers find the adapter through device()
    NIBBLER_TRY(platform::read_share(d));
    g_device = d;
    return d;
}

// Whether somebody in the process has called start(). The flags are the context's: without start() they are the
// defaults, and every wait would be slow.
bool started() {
    unsigned flags = 0;
    if (cudaGetDeviceFlags(&flags) == cudaSuccess) return (flags & cudaDeviceScheduleMask) == cudaDeviceScheduleSpin;
    (void)cudaGetLastError();
    return false;
}

Result<Device> start_for(Host* host) {
    const bool first = !started();
    const auto d = start();
    if (!d) return std::unexpected(d.error());
    if (first && host) host->log(Host::Level::info, describe(*d));
    return d->facts();
}

Result<Memory> free_now() {
    size_t free = 0, total = 0;
    NIBBLER_CUDA(cudaMemGetInfo(&free, &total));
    const auto m = system_memory();
    if (!m) return std::unexpected(m.error());
    const auto left = [](uint64_t all, uint64_t used) { return all - std::min(all, used); };
    return Memory{.most = free, .gpu = left(m->share, m->share_used), .ram = m->ram_free, .one = m->unified,
                  .mapped = m->shared_segment ? left(m->shared_segment, m->shared_used) : UINT64_MAX,
                  .commit = m->commit_free ? m->commit_free : UINT64_MAX};
}

Result<Gpu::Held> held_now() {
    if (const auto m = process_memory()) return Gpu::Held{{.gpu = m->dedicated, .mapped = m->shared}, true};
    const Held own = held();
    return Gpu::Held{{.gpu = own.device, .mapped = own.pinned}, false};
}

}  // namespace

const Gpu kNvidia{.maker = "nvidia", .start = start_for, .memory = free_now, .held = held_now,
                  .keep_display = platform::keep_display};

Result<> check(cudaError_t status, std::string_view what) {
    if (status == cudaSuccess) return {};
    return fail("{}: {} ({})", what, cudaGetErrorString(status), static_cast<int>(status));
}

Device DeviceInfo::facts() const {
    return {std::format("{}.{}", cc_major, cc_minor), name, sms, integrated, cuda_total,
            std::format("CUDA {}.{}", driver_version / 1000, driver_version % 1000 / 10)};
}

const DeviceInfo& device() { return g_device; }

Result<> check_driver() {
    int driver = 0, runtime = 0;
    NIBBLER_CUDA(cudaDriverGetVersion(&driver));   // neither call makes a context
    NIBBLER_CUDA(cudaRuntimeGetVersion(&runtime));
    if (driver == 0)
        return fail("no NVIDIA driver was found: install one for CUDA {}.{} or newer", runtime / 1000, runtime % 1000 / 10);
    if (driver < runtime) return too_old(driver, runtime);
    return {};
}

Result<DeviceInfo> start() {
    NIBBLER_TRY(check_driver());
    if (started()) return read();
    const auto early = [](cudaError_t status, std::string_view what) -> Result<> {
        if (status == cudaErrorInsufficientDriver || status == cudaErrorCallRequiresNewerDriver) {
            int driver = 0;
            (void)cudaDriverGetVersion(&driver);
            return too_old(driver, CUDART_VERSION);
        }
        if (status == cudaErrorNoDevice) return no_gpu();
        return check(status, what);
    };
    // How a thread waits is fixed when the context is made, so the flags come first.
    NIBBLER_TRY(early(cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleSpin), "cudaSetDeviceFlags"));
    int count = 0;
    NIBBLER_TRY(early(cudaGetDeviceCount(&count), "cudaGetDeviceCount"));
    if (count < 1) return no_gpu();
    NIBBLER_TRY(early(cudaSetDevice(0), "cudaSetDevice"));
    NIBBLER_TRY(early(cudaFree(nullptr), "making the CUDA context"));   // now, not inside the first call that matters
    platform::stay_fast();
    return read();
}

Result<DeviceInfo> attach() {
    if (!started()) return fail("the GPU has not been started");
    return read();
}

Result<SystemMemory> system_memory(const HeldMemory* freed) {
    auto m = platform::read_memory();
    if (m && freed) *m = given_back(*m, *freed);
    return m;
}

SystemMemory given_back(SystemMemory m, const HeldMemory& freed) {
    const auto take = [](uint64_t& used, uint64_t bytes) { used -= std::min(used, bytes); };
    const uint64_t ram = freed.mapped + freed.ram + (m.unified ? freed.gpu : 0);
    take(m.share_used, m.unified ? ram : freed.gpu);
    take(m.shared_used, freed.mapped);
    if (m.ram_free) m.ram_free = std::min(m.ram_free + ram, m.ram_total ? m.ram_total : UINT64_MAX);
    if (m.commit_free) m.commit_free += freed.gpu + ram;
    return m;
}

std::string describe(const DeviceInfo& d) {
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    return std::format(
        "device: {}, compute capability {}.{}, {} SMs, L2 {} MiB, driver {}, runtime {}, stream priorities {}..{}\n"
        "memory: {:.2f} GiB ({}), {:.2f} GiB of it used by all programs at the start; CUDA sees {:.1f} GiB free of "
        "{:.1f} GiB\n",
        d.name, d.cc_major, d.cc_minor, d.sms, d.l2_bytes >> 20, d.driver_version, d.runtime_version, d.priority_least,
        d.priority_greatest, d.share_bytes / gib, platform::share_source(d), d.share_used / gib, d.cuda_free / gib,
        d.cuda_total / gib);
}

void note_held(int64_t device_bytes, int64_t pinned_bytes) {
    g_held_device.fetch_add(device_bytes, std::memory_order_relaxed);
    g_held_pinned.fetch_add(pinned_bytes, std::memory_order_relaxed);
}

Held held() {
    const auto read = [](const std::atomic<int64_t>& n) {
        return static_cast<uint64_t>(std::max<int64_t>(0, n.load(std::memory_order_relaxed)));
    };
    return {read(g_held_device), read(g_held_pinned)};
}

}  // namespace nibbler::gpu
