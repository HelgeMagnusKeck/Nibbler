// device_windows.cpp - the Windows side of device.h: the GPU's own memory and who uses it (DXGI and the performance
// counters; CUDA cannot say where a block lies), power requests, CPU sets.
#include <windows.h>
#include <dxgi.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <powrprof.h>

#include <algorithm>
#include <cwchar>
#include <format>
#include <mutex>
#include <string_view>
#include <vector>

#include "sdk/nvidia/platform.h"

namespace nibbler::gpu {

namespace {

HANDLE g_power_request = nullptr;   // lives until the process ends

HANDLE power_request(const wchar_t* why) {
    REASON_CONTEXT reason{};
    reason.Version = POWER_REQUEST_CONTEXT_VERSION;
    reason.Flags = POWER_REQUEST_CONTEXT_SIMPLE_STRING;
    reason.Reason.SimpleReasonString = const_cast<wchar_t*>(why);
    const HANDLE h = PowerCreateRequest(&reason);
    return h == INVALID_HANDLE_VALUE ? nullptr : h;
}

// What keep_display() works with. Computers with an RTX Spark have stopped with the bug check 0x19C, Windows waiting for
// the display to turn on, after they had gone to standby under a working GPU. So the display stays on while there is
// work. One that is off already is left off: the request would turn it on under that very load.
struct Display {
    std::mutex mutex;              // of the four flags
    bool wanted = false;           // there is work, or was a moment ago
    bool ending = false;           // the timer may end that
    bool lit = false;              // the display is on
    bool held = false;             // the request is set
    HANDLE request = nullptr;      // null: closed
    PTP_TIMER timer = nullptr;
    HPOWERNOTIFY notices = nullptr;

    void settle() {
        const bool hold = wanted && lit;
        if (hold == held) return;
        if (hold) held = PowerSetRequest(request, PowerRequestDisplayRequired) != 0;
        else PowerClearRequest(request, PowerRequestDisplayRequired), held = false;
    }
    bool open();
    void close();
};
Display g_display;

void CALLBACK on_linger_over(PTP_CALLBACK_INSTANCE, void*, PTP_TIMER) {
    std::lock_guard lock(g_display.mutex);
    if (!g_display.ending) return;   // work has come meanwhile
    g_display.wanted = false;
    g_display.settle();
}

// Called with the present state right after the registration, then with every change.
ULONG CALLBACK on_display_state(void*, ULONG type, void* data) {
    const auto* s = static_cast<const POWERBROADCAST_SETTING*>(data);
    if (type != PBT_POWERSETTINGCHANGE || !s || s->PowerSetting != GUID_CONSOLE_DISPLAY_STATE) return 0;
    std::lock_guard lock(g_display.mutex);
    g_display.lit = s->Data[0] != 0;   // 0 off, 1 on, 2 dimmed
    g_display.settle();
    return 0;
}

bool Display::open() {
    request = power_request(L"Nibbler's model is working");
    if (!request) return false;
    timer = CreateThreadpoolTimer(on_linger_over, nullptr, nullptr);
    if (!timer) return CloseHandle(request), request = nullptr, false;
    static DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS to{on_display_state, nullptr};
    if (PowerSettingRegisterNotification(&GUID_CONSOLE_DISPLAY_STATE, DEVICE_NOTIFY_CALLBACK, &to, &notices) != ERROR_SUCCESS) {
        notices = nullptr;
        std::lock_guard lock(mutex);
        lit = true;   // not known: as if it were on
    }
    return true;
}

// The functions that wait for callbacks are called without the mutex, which the callbacks take.
void Display::close() {
    {
        std::lock_guard lock(mutex);
        wanted = ending = false;
        settle();
    }
    if (notices) PowerSettingUnregisterNotification(notices), notices = nullptr;
    SetThreadpoolTimer(timer, nullptr, 0, 0);
    WaitForThreadpoolTimerCallbacks(timer, TRUE);
    CloseThreadpoolTimer(timer), timer = nullptr;
    CloseHandle(request), request = nullptr;
    lit = false;
}

// Sums the values of all instances of a wildcard counter path whose name starts with `prefix` and names the adapter.
Result<uint64_t> sum_counter(const wchar_t* path, const std::wstring& prefix, uint32_t luid_low, int32_t luid_high) {
    const auto none = [](PDH_STATUS s) {   // no instance: a process that has not touched the GPU
        return s == static_cast<PDH_STATUS>(PDH_NO_DATA) || s == static_cast<PDH_STATUS>(PDH_CSTATUS_NO_INSTANCE);
    };
    PDH_HQUERY query = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) return fail("PdhOpenQuery failed");
    PDH_HCOUNTER counter = nullptr;
    PDH_STATUS s = PdhAddEnglishCounterW(query, path, 0, &counter);
    if (s == ERROR_SUCCESS) s = PdhCollectQueryData(query);
    if (s != ERROR_SUCCESS) {
        PdhCloseQuery(query);
        if (none(s)) return 0;
        return fail("the GPU memory counters cannot be read (0x{:08x})", static_cast<uint32_t>(s));
    }
    DWORD size = 0, count = 0;
    PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE | PDH_FMT_NOCAP100, &size, &count, nullptr);
    std::vector<unsigned char> buffer(size + 64);
    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buffer.data());
    s = PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE | PDH_FMT_NOCAP100, &size, &count, items);
    PdhCloseQuery(query);
    if (none(s)) return 0;
    if (s != ERROR_SUCCESS) return fail("the GPU memory counters cannot be read (0x{:08x})", static_cast<uint32_t>(s));
    wchar_t luid[64];
    std::swprintf(luid, 64, L"luid_0x%08X_0x%08X", static_cast<unsigned>(luid_high), luid_low);
    uint64_t sum = 0;
    for (DWORD i = 0; i < count; ++i) {
        const std::wstring_view name(items[i].szName);
        if (name.starts_with(prefix) && name.find(luid) != name.npos)
            sum += static_cast<uint64_t>(items[i].FmtValue.largeValue);
    }
    return sum;
}

// CUDA's adapter once device() is known; before that the NVIDIA adapter with the most memory. False: DXGI has none.
bool find_adapter(DXGI_ADAPTER_DESC1& found) {
    const DeviceInfo& dev = device();
    const bool known = dev.cc_major != 0;
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return false;
    bool ok = false;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            const bool match = known ? desc.AdapterLuid.LowPart == dev.luid_low && desc.AdapterLuid.HighPart == dev.luid_high
                                     : desc.VendorId == 0x10de &&
                                           desc.DedicatedVideoMemory > (ok ? found.DedicatedVideoMemory : 0);
            if (match) found = desc, ok = true;
        }
        adapter->Release();
    }
    factory->Release();
    return ok;
}

}  // namespace

namespace platform {

Result<> read_share(DeviceInfo& d) {
    DXGI_ADAPTER_DESC1 desc{};
    if (!find_adapter(desc)) return fail("DXGI does not list the CUDA device");
    d.share_bytes = desc.DedicatedVideoMemory;
    const auto used = share_used();
    if (!used) return std::unexpected(used.error());
    d.share_used = *used;
    return {};
}

const char* share_source(const DeviceInfo& d) { return d.integrated ? "the GPU's share" : "the GPU's own"; }

// Windows may refuse any of these, for example to a program started over SSH. The server works without them.
void stay_fast() {
    if (!g_power_request) {
        g_power_request = power_request(L"Nibbler serves a language model");
        if (g_power_request) PowerSetRequest(g_power_request, PowerRequestSystemRequired);
    }
    PROCESS_POWER_THROTTLING_STATE state{};
    state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
    state.StateMask = 0;
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state, sizeof state);
}

void keep_display(bool on, int32_t linger_s) {
    Display& d = g_display;
    if (on) {
        if (!d.request && !d.open()) return;
        SetThreadpoolTimer(d.timer, nullptr, 0, 0);
        std::lock_guard lock(d.mutex);
        d.wanted = true, d.ending = false;
        d.settle();
        return;
    }
    if (!d.request) return;
    if (linger_s <= 0) return d.close();
    {
        std::lock_guard lock(d.mutex);
        d.ending = true;
    }
    ULARGE_INTEGER due;
    due.QuadPart = static_cast<ULONGLONG>(-10'000'000LL * linger_s);   // in 100 ns, negative: from now
    FILETIME at{due.LowPart, due.HighPart};
    SetThreadpoolTimer(d.timer, &at, 0, 1000);
}

// Sleep() counts in the system's ticks, up to 15.6 ms; this timer does not.
void nap() {
    struct Timer {
        HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        ~Timer() {
            if (h) CloseHandle(h);
        }
    };
    thread_local const Timer timer;
    LARGE_INTEGER due;
    due.QuadPart = -5000;   // in 100 ns
    if (timer.h && SetWaitableTimer(timer.h, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer.h, 20);
    else Sleep(1);
}

Result<Pool> memory_pool() {
    const auto used = share_used();
    if (!used) return std::unexpected(used.error());
    const uint64_t total = device().share_bytes;
    return Pool{total, total > *used ? total - *used : 0, false};
}

Result<SystemMemory> read_memory() {
    SystemMemory m;
    DXGI_ADAPTER_DESC1 desc{};
    if (!find_adapter(desc)) return fail("no NVIDIA GPU was found");
    m.share = desc.DedicatedVideoMemory;
    m.shared_segment = desc.SharedSystemMemory;
    const uint32_t low = desc.AdapterLuid.LowPart;
    const int32_t high = desc.AdapterLuid.HighPart;
    const auto dedicated = sum_counter(L"\\GPU Adapter Memory(*)\\Dedicated Usage", L"luid_", low, high);
    if (!dedicated) return std::unexpected(dedicated.error());
    const auto shared = sum_counter(L"\\GPU Adapter Memory(*)\\Shared Usage", L"luid_", low, high);
    if (!shared) return std::unexpected(shared.error());
    m.share_used = *dedicated, m.shared_used = *shared;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms))
        m.ram_total = ms.ullTotalPhys, m.ram_free = ms.ullAvailPhys, m.commit_free = ms.ullAvailPageFile;
    ULONGLONG kib = 0;
    if (GetPhysicallyInstalledSystemMemory(&kib)) m.ram_installed = static_cast<uint64_t>(kib) * 1024;
    return m;
}

}  // namespace platform

Result<MemoryCounters> process_memory() {
    const DeviceInfo& dev = device();
    const DWORD pid = GetCurrentProcessId();
    const std::wstring prefix = std::format(L"pid_{}_", pid);
    const auto one = [&](const wchar_t* what) {
        return sum_counter(std::format(L"\\GPU Process Memory(pid_{}_*)\\{}", pid, what).c_str(), prefix, dev.luid_low,
                           dev.luid_high);
    };
    const auto dedicated = one(L"Dedicated Usage"), shared = one(L"Shared Usage");
    if (!dedicated) return std::unexpected(dedicated.error());
    if (!shared) return std::unexpected(shared.error());
    return MemoryCounters{*dedicated, *shared};
}

Result<uint64_t> share_used() {
    return sum_counter(L"\\GPU Adapter Memory(*)\\Dedicated Usage", L"luid_", device().luid_low, device().luid_high);
}

Result<int> pin_launch_thread(int preferred) {
    ULONG length = 0;
    GetSystemCpuSetInformation(nullptr, 0, &length, GetCurrentProcess(), 0);
    std::vector<unsigned char> buffer(length);
    if (!GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()), length, &length,
                                    GetCurrentProcess(), 0))
        return fail("GetSystemCpuSetInformation failed ({})", GetLastError());
    struct Cpu {
        ULONG id;
        int logical;
        int efficiency;
    };
    std::vector<Cpu> cpus;
    int fastest = -1;
    for (ULONG offset = 0; offset < length;) {
        const auto* e = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + offset);
        if (e->Type == CpuSetInformation) {
            cpus.push_back({e->CpuSet.Id, e->CpuSet.LogicalProcessorIndex, e->CpuSet.EfficiencyClass});
            fastest = std::max(fastest, static_cast<int>(e->CpuSet.EfficiencyClass));
        }
        offset += e->Size;
    }
    const Cpu* pick = nullptr;
    for (const Cpu& c : cpus)
        if (c.efficiency == fastest && (pick == nullptr || c.logical == preferred)) pick = &c;
    if (!pick) return fail("Windows lists no CPU set");
    // A CPU set is the soft form of affinity. The highest priority of the normal class stays below the threads whose
    // delay would hurt the whole system.
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), &pick->id, 1))
        return fail("SetThreadSelectedCpuSets failed ({})", GetLastError());
    if (!SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST))
        return fail("SetThreadPriority failed ({})", GetLastError());
    return pick->logical;
}

void unpin_helper_thread() {}   // selected CPU sets are not inherited

}  // namespace nibbler::gpu
