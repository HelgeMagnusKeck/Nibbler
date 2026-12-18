// device.cpp - start-up of the GPU and the process: CUDA flags and checks, keep-awake, QoS, CPU sets, the
// display/suspend gate. Everything here runs once at start; nothing is on a hot path.
#ifdef _WIN32
#include <windows.h>
#include <powrprof.h>
#include <dxgi.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fstream>
#endif

#include <algorithm>
#include <cstring>
#include <format>
#include <vector>

#include "src/gpu/gpu.h"

#ifdef _WIN32
#define FP4_SHARE_SOURCE "DXGI dedicated"
#else
#define FP4_SHARE_SOURCE "Linux: the unified pool, cudaMemGetInfo total"
#endif

namespace fp4::gpu {

namespace {

DeviceInfo g_device;
#ifdef _WIN32
HANDLE g_power_request = nullptr;   // lives until the process ends
#endif

#ifdef _WIN32
Result<uint64_t> share_size(uint32_t luid_low, int32_t luid_high) {
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))))
        return fail("CreateDXGIFactory1 failed");
    uint64_t bytes = 0;
    bool found = false;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.AdapterLuid.LowPart == luid_low &&
            desc.AdapterLuid.HighPart == luid_high) {
            bytes = desc.DedicatedVideoMemory;
            found = true;
        }
        adapter->Release();
    }
    factory->Release();
    if (!found) return fail("no DXGI adapter has the CUDA device's LUID");
    return bytes;
}

#else
// Linux (DGX Spark, GB10): there is no carve-out. The GPU allocates from the one pool of unified memory that
// cudaMemGetInfo reports, so that pool is "the share".
Result<uint64_t> share_size(uint32_t, int32_t) {
    size_t free = 0, total = 0;
    FP4_CUDA(cudaMemGetInfo(&free, &total));
    return static_cast<uint64_t>(total);
}

#endif
}  // namespace

Result<void> check(cudaError_t status, std::string_view what) {
    if (status == cudaSuccess) return {};
    return fail("{}: {} ({})", what, cudaGetErrorString(status), static_cast<int>(status));
}

const DeviceInfo& device() { return g_device; }

Result<DeviceInfo> start(const StartOptions& options) {
    // Plain words for the two ways a start fails on another laptop before anything is checked (docs/spec/15 2.1:
    // the device needs driver 616.41 or later; the driver must support the CUDA runtime this build talks to).
    constexpr const char* kNotN1X = "this build runs only on the NVIDIA N1X (compute capability 12.1)";
    auto too_old = [](int driver, int runtime) {
        return fail("the NVIDIA driver is too old: it supports CUDA {}.{}, this build needs CUDA {}.{}. Update the NVIDIA "
                    "driver to 616.41 or later (one for CUDA {}.{}: NVIDIA app > Drivers), then start again",
                    driver / 1000, driver % 1000 / 10, runtime / 1000, runtime % 1000 / 10, runtime / 1000,
                    runtime % 1000 / 10);
    };
    int driver = 0, runtime = 0;
    FP4_CUDA(cudaDriverGetVersion(&driver));    // neither call creates a context
    FP4_CUDA(cudaRuntimeGetVersion(&runtime));
    if (driver == 0)
        return fail("no NVIDIA driver was found: install the NVIDIA driver 616.41 or later; {}", kNotN1X);
    if (driver < runtime) return too_old(driver, runtime);
    auto early = [&](cudaError_t status, std::string_view what) -> Result<void> {
        if (status == cudaErrorInsufficientDriver || status == cudaErrorCallRequiresNewerDriver)
            return too_old(driver, std::max(runtime, CUDART_VERSION));
        if (status == cudaErrorNoDevice) return fail("no NVIDIA GPU was found: {}", kNotN1X);
        return check(status, what);
    };
    // The waiting policy is fixed when the context is created, so it must be set before any other call.
    unsigned flags = cudaDeviceMapHost | (options.spin_wait ? cudaDeviceScheduleSpin : cudaDeviceScheduleAuto);
    FP4_TRY(early(cudaSetDeviceFlags(flags), "cudaSetDeviceFlags"));
    int count = 0;
    FP4_TRY(early(cudaGetDeviceCount(&count), "cudaGetDeviceCount"));
    if (count < 1) return fail("no NVIDIA GPU was found: {}", kNotN1X);
    FP4_TRY(early(cudaSetDevice(0), "cudaSetDevice"));
    FP4_TRY(early(cudaFree(nullptr), "cudaFree(nullptr)"));   // creates the context now, not inside the first timed call

    DeviceInfo d;
    cudaDeviceProp prop{};
    FP4_CUDA(cudaGetDeviceProperties(&prop, 0));
    d.name = prop.name;
    int integrated = 0, can_map = 0;
    FP4_CUDA(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, 0));
    FP4_CUDA(cudaDeviceGetAttribute(&d.cc_major, cudaDevAttrComputeCapabilityMajor, 0));
    FP4_CUDA(cudaDeviceGetAttribute(&d.cc_minor, cudaDevAttrComputeCapabilityMinor, 0));
    FP4_CUDA(cudaDeviceGetAttribute(&d.l2_bytes, cudaDevAttrL2CacheSize, 0));
    FP4_CUDA(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0));
    FP4_CUDA(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0));
    if (d.cc_major != 12 || d.cc_minor != 1 || !integrated || !can_map)
        return fail("{}; this computer's GPU is '{}' (compute capability {}.{}, integrated {}, can map host memory {})",
                    kNotN1X, d.name, d.cc_major, d.cc_minor, integrated, can_map);
    d.driver_version = driver;
    d.runtime_version = runtime;
    FP4_CUDA(cudaMemGetInfo(&d.cuda_free, &d.cuda_total));
    FP4_CUDA(cudaDeviceGetStreamPriorityRange(&d.priority_least, &d.priority_greatest));
    std::memcpy(&d.luid_low, prop.luid, 4);
    std::memcpy(&d.luid_high, prop.luid + 4, 4);
    g_device = d;   // the counters below filter by this LUID

    auto share = share_size(d.luid_low, d.luid_high);
    if (!share) return std::unexpected(share.error());
    d.share_bytes = *share;
    auto used = adapter_dedicated_used();
    if (!used) return std::unexpected(used.error());
    d.share_used = *used;
    g_device = d;

#ifdef _WIN32
    if (options.keep_awake && !g_power_request) {
        REASON_CONTEXT reason{};
        reason.Version = POWER_REQUEST_CONTEXT_VERSION;
        reason.Flags = POWER_REQUEST_CONTEXT_SIMPLE_STRING;
        reason.Reason.SimpleReasonString = const_cast<wchar_t*>(L"FP4 engine: the GPU is working");
        g_power_request = PowerCreateRequest(&reason);
        if (g_power_request == INVALID_HANDLE_VALUE) {
            g_power_request = nullptr;
            return fail("PowerCreateRequest failed ({})", GetLastError());
        }
        if (!PowerSetRequest(g_power_request, PowerRequestSystemRequired) ||
            !PowerSetRequest(g_power_request, PowerRequestDisplayRequired))
            return fail("PowerSetRequest failed ({})", GetLastError());
    }
    if (options.high_qos) {
        PROCESS_POWER_THROTTLING_STATE state{};
        state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
        state.StateMask = 0;
        if (!SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state, sizeof state))
            return fail("SetProcessInformation(ProcessPowerThrottling) failed ({})", GetLastError());
    }
#else
    // Linux: a DGX Spark is a server without display sleep or Windows' power throttling; keep_awake and high_qos
    // have nothing to do.
    (void)options;
#endif
    return d;
}

std::string describe(const DeviceInfo& d) {
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    return std::format(
        "device: {}, cc {}.{}, {} SMs, L2 {} MiB, driver {}, runtime {}, stream priorities {}..{}\n"
        "memory: share {:.2f} GiB (" FP4_SHARE_SOURCE "), {:.2f} GiB of it used by all processes at start; "
        "cudaMemGetInfo {:.1f} GiB free of {:.1f} GiB (share + lent Windows RAM)\n",
        d.name, d.cc_major, d.cc_minor, d.sms, d.l2_bytes >> 20, d.driver_version, d.runtime_version,
        d.priority_least, d.priority_greatest, d.share_bytes / gib, d.share_used / gib, d.cuda_free / gib,
        d.cuda_total / gib);
}

#ifdef _WIN32
Result<int> pin_launch_thread(int preferred_logical) {
    ULONG length = 0;
    GetSystemCpuSetInformation(nullptr, 0, &length, GetCurrentProcess(), 0);
    std::vector<unsigned char> buffer(length);
    auto* info = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data());
    if (!GetSystemCpuSetInformation(info, length, &length, GetCurrentProcess(), 0))
        return fail("GetSystemCpuSetInformation failed ({})", GetLastError());
    struct Cpu {
        ULONG id;
        int logical;
        int efficiency;
    };
    std::vector<Cpu> cpus;
    int fastest = -1;
    for (ULONG offset = 0; offset < length;) {
        auto* e = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + offset);
        if (e->Type == CpuSetInformation) {
            cpus.push_back({e->CpuSet.Id, e->CpuSet.LogicalProcessorIndex, e->CpuSet.EfficiencyClass});
            fastest = std::max(fastest, static_cast<int>(e->CpuSet.EfficiencyClass));
        }
        offset += e->Size;
    }
    const Cpu* pick = nullptr;
    for (const Cpu& c : cpus)
        if (c.efficiency == fastest && (pick == nullptr || c.logical == preferred_logical)) pick = &c;
    if (!pick) return fail("no CPU set found");
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), &pick->id, 1))
        return fail("SetThreadSelectedCpuSets failed ({})", GetLastError());
    if (!SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST))
        return fail("SetThreadPriority failed ({})", GetLastError());
    return pick->logical;
}

// ---------------------------------------------------------------------------------------------- PowerGate

unsigned long __stdcall PowerGate::on_display(void* context, unsigned long type, void* setting) {
    auto* gate = static_cast<PowerGate*>(context);
    if (type == PBT_POWERSETTINGCHANGE && setting) {
        auto* s = static_cast<POWERBROADCAST_SETTING*>(setting);
        if (s->PowerSetting == GUID_CONSOLE_DISPLAY_STATE && s->DataLength >= sizeof(DWORD)) {
            DWORD state = 0;
            std::memcpy(&state, s->Data, sizeof state);   // 0 off, 1 on, 2 dimmed (still on)
            gate->display_on_.store(state != 0, std::memory_order_release);
            gate->changes_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return 0;
}

unsigned long __stdcall PowerGate::on_suspend(void* context, unsigned long type, void*) {
    auto* gate = static_cast<PowerGate*>(context);
    if (type == PBT_APMSUSPEND) gate->suspended_.store(true, std::memory_order_release);
    if (type == PBT_APMRESUMEAUTOMATIC || type == PBT_APMRESUMESUSPEND)
        gate->suspended_.store(false, std::memory_order_release);
    gate->changes_.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

Result<std::unique_ptr<PowerGate>> PowerGate::open() {
    std::unique_ptr<PowerGate> gate(new PowerGate());
    // The subscribe parameters must outlive the registrations: they live in the gate.
    auto* params = new DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS[2];
    gate->params_ = params;
    params[0] = {&PowerGate::on_display, gate.get()};
    params[1] = {&PowerGate::on_suspend, gate.get()};
    HPOWERNOTIFY display = nullptr, suspend = nullptr;
    DWORD r = PowerSettingRegisterNotification(&GUID_CONSOLE_DISPLAY_STATE, DEVICE_NOTIFY_CALLBACK, &params[0], &display);
    if (r != ERROR_SUCCESS) return fail("PowerSettingRegisterNotification(display state) failed ({})", r);
    gate->display_handle_ = display;
    r = PowerRegisterSuspendResumeNotification(DEVICE_NOTIFY_CALLBACK, &params[1], &suspend);
    if (r != ERROR_SUCCESS) return fail("PowerRegisterSuspendResumeNotification failed ({})", r);
    gate->suspend_handle_ = suspend;
    return gate;
}

PowerGate::~PowerGate() {
    if (display_handle_) PowerSettingUnregisterNotification(static_cast<HPOWERNOTIFY>(display_handle_));
    if (suspend_handle_) PowerUnregisterSuspendResumeNotification(static_cast<HPOWERNOTIFY>(suspend_handle_));
    delete[] static_cast<DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS*>(params_);
}

#else
// Linux: the fast cores are those with the highest cpu_capacity (GB10: 10 Cortex-X925, 10 Cortex-A725). Hard
// affinity (sched_setaffinity) in place of Windows' CPU sets, and a raised priority (nice -5; THREAD_PRIORITY_HIGHEST
// is two steps above normal) where the process may raise it.
Result<int> pin_launch_thread(int preferred_logical) {
    const int n = static_cast<int>(sysconf(_SC_NPROCESSORS_CONF));
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    sched_getaffinity(0, sizeof allowed, &allowed);
    std::vector<int> cap(static_cast<size_t>(std::max(n, 0)), -1);
    int fastest = -1;
    for (int c = 0; c < n; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        std::ifstream f(std::format("/sys/devices/system/cpu/cpu{}/cpu_capacity", c));
        int v = 1024;
        if (f) f >> v;
        cap[static_cast<size_t>(c)] = v;
        fastest = std::max(fastest, v);
    }
    int pick = -1;
    for (int c = 0; c < n; ++c)
        if (cap[static_cast<size_t>(c)] == fastest && (pick < 0 || c == preferred_logical)) pick = c;
    if (pick < 0) return fail("no CPU found");
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(pick, &one);
    if (const int e = pthread_setaffinity_np(pthread_self(), sizeof one, &one); e != 0)
        return fail("pthread_setaffinity_np failed ({})", e);
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), -5);   // not allowed: stays at normal
    return pick;
}

// ---------------------------------------------------------------------------------------------- PowerGate

// Linux: no display-state or suspend notifications to follow on a server; the gate stays open.
Result<std::unique_ptr<PowerGate>> PowerGate::open() { return std::unique_ptr<PowerGate>(new PowerGate()); }

PowerGate::~PowerGate() = default;

#endif

}  // namespace fp4::gpu
