// counters.cpp - Windows' GPU memory counters for this process and for the adapter. CUDA cannot say whether a
// cudaMalloc block lies in the share or in borrowed Windows RAM; these counters can (lab/memory 1, S15 2.2).
#ifdef _WIN32
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#endif

#include <cwchar>
#include <format>
#include <vector>

#include "src/gpu/gpu.h"

namespace fp4::gpu {
#ifdef _WIN32

namespace {

// Sums the values of all instances of `path` (a wildcard counter path) whose name starts with `prefix` and
// contains the CUDA adapter's LUID.
Result<uint64_t> sum_counter(const wchar_t* path, const std::wstring& prefix) {
    PDH_HQUERY query = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) return fail("PdhOpenQuery failed");
    PDH_HCOUNTER counter = nullptr;
    PDH_STATUS s = PdhAddEnglishCounterW(query, path, 0, &counter);
    if (s == ERROR_SUCCESS) s = PdhCollectQueryData(query);
    if (s != ERROR_SUCCESS) {
        PdhCloseQuery(query);
        return fail("PDH counter query failed (0x{:08x})", static_cast<uint32_t>(s));
    }
    DWORD size = 0, count = 0;
    PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE | PDH_FMT_NOCAP100, &size, &count, nullptr);
    std::vector<unsigned char> buffer(size + 64);
    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buffer.data());
    s = PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE | PDH_FMT_NOCAP100, &size, &count, items);
    PdhCloseQuery(query);
    // No instance at all (a process that has not touched the GPU yet) reads as zero.
    if (s == static_cast<PDH_STATUS>(PDH_CSTATUS_NO_INSTANCE) || s == static_cast<PDH_STATUS>(PDH_NO_DATA)) return 0;
    if (s != ERROR_SUCCESS) return fail("PdhGetFormattedCounterArray failed (0x{:08x})", static_cast<uint32_t>(s));
    const DeviceInfo& d = device();
    wchar_t luid[64];
    std::swprintf(luid, 64, L"luid_0x%08X_0x%08X", static_cast<unsigned>(d.luid_high), d.luid_low);
    uint64_t sum = 0;
    for (DWORD i = 0; i < count; ++i) {
        std::wstring_view name(items[i].szName);
        if (!name.starts_with(prefix) || name.find(luid) == std::wstring_view::npos) continue;
        sum += static_cast<uint64_t>(items[i].FmtValue.largeValue);
    }
    return sum;
}

}  // namespace

Result<MemoryCounters> process_memory() {
    wchar_t dedicated[128], shared[128];
    const unsigned long pid = GetCurrentProcessId();
    std::swprintf(dedicated, 128, L"\\GPU Process Memory(pid_%lu_*)\\Dedicated Usage", pid);
    std::swprintf(shared, 128, L"\\GPU Process Memory(pid_%lu_*)\\Shared Usage", pid);
    const std::wstring prefix = std::format(L"pid_{}_", pid);
    auto d = sum_counter(dedicated, prefix);
    if (!d) return std::unexpected(d.error());
    auto s = sum_counter(shared, prefix);
    if (!s) return std::unexpected(s.error());
    return MemoryCounters{*d, *s};
}

Result<uint64_t> adapter_dedicated_used() {
    return sum_counter(L"\\GPU Adapter Memory(*)\\Dedicated Usage", L"luid_");
}

#else

// Linux (GB10): no per-process dedicated/shared counters and no carve-out. "Dedicated" is what CUDA reports in use
// of the unified pool (all processes, device and pinned host memory alike); "shared" is not told apart (0).
Result<MemoryCounters> process_memory() {
    size_t free = 0, total = 0;
    FP4_CUDA(cudaMemGetInfo(&free, &total));
    return MemoryCounters{static_cast<uint64_t>(total - free), 0};
}

Result<uint64_t> adapter_dedicated_used() {
    size_t free = 0, total = 0;
    FP4_CUDA(cudaMemGetInfo(&free, &total));
    return static_cast<uint64_t>(total - free);
}

#endif
}  // namespace fp4::gpu
