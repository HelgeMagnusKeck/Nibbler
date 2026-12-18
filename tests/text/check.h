// Shared helpers of the tokenizer tests: pass/fail counting, files, timing, the loaded tokenizer.
#pragma once

#ifdef _WIN32
#include <windows.h>
#else
#include "linux/win32_min.h"
#include "linux/test_platform.h"
#endif

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

#include "src/text/tokenizer.h"

namespace fp4::text::test {

struct Tally {
    long long checks = 0;
    long long fails = 0;
};
inline Tally g_tally;

// Counts a check; prints the message only when it fails (at most 20 failure lines per run).
inline bool expect(bool ok, const char* fmt, ...) {
    ++g_tally.checks;
    if (ok) return true;
    if (++g_tally.fails <= 20) {
        std::va_list ap;
        va_start(ap, fmt);
        std::printf("  FAIL ");
        std::vprintf(fmt, ap);
        std::printf("\n");
        va_end(ap);
    }
    return false;
}

inline bool read_all(const std::string& path, std::string& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    out.clear();
    char buf[1 << 16];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    std::fclose(f);
    return true;
}

inline double now_s() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double>(C::now().time_since_epoch()).count();
}

// First index where two id lists differ (or the shorter length).
inline std::size_t first_difference(const std::vector<TokenId>& a, const std::vector<TokenId>& b) {
    std::size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
    return i;
}
#ifdef _WIN32

// Pins the calling thread to one core of the fastest kind (the N1X has two kinds of cores) while it lives, so that
// speed runs compare; `what` says which core.
struct Pin {
    DWORD_PTR old = 0;
    std::string what = "not pinned";
    Pin() {
        ULONG len = 0;
        GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
        std::vector<char> buf(len);
        if (len == 0 || !GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buf.data()), len, &len,
                                                    GetCurrentProcess(), 0))
            return;
        int best_class = -1, best_index = -1, cores = 0;
        for (ULONG at = 0; at < len;) {
            const auto* e = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + at);
            if (e->Type == CpuSetInformation && e->CpuSet.Group == 0) {
                ++cores;
                if (e->CpuSet.EfficiencyClass >= best_class) {  // the last core of the fastest class
                    best_class = e->CpuSet.EfficiencyClass;
                    best_index = e->CpuSet.LogicalProcessorIndex;
                }
            }
            at += e->Size;
        }
        if (best_index < 0) return;
        old = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << best_index);
        if (old != 0)
            what = "pinned to core " + std::to_string(best_index) + " of " + std::to_string(cores) +
                   " (efficiency class " + std::to_string(best_class) + ", the fastest kind)";
    }
    ~Pin() {
        if (old != 0) SetThreadAffinityMask(GetCurrentThread(), old);
    }
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;
};

// How busy all cores of the machine were between construction and busy() (0 to 1): other agents share this machine.
struct MachineLoad {
    ULONGLONG idle0 = 0, total0 = 0;
    static void sample(ULONGLONG& idle, ULONGLONG& total) {
        FILETIME i, k, u;
        GetSystemTimes(&i, &k, &u);
        const auto v = [](FILETIME f) { return (static_cast<ULONGLONG>(f.dwHighDateTime) << 32) | f.dwLowDateTime; };
        idle = v(i);
        total = v(k) + v(u);  // kernel time includes idle time
    }
    MachineLoad() { sample(idle0, total0); }
    double busy() const {
        ULONGLONG idle, total;
        sample(idle, total);
        const double t = static_cast<double>(total - total0);
        return t > 0 ? 1.0 - static_cast<double>(idle - idle0) / t : 0.0;
    }
};
#else
using fp4_linux_test::Pin;
using fp4_linux_test::MachineLoad;
#endif

// The test sections; each prints one or more summary lines.
void test_basalt_goldens(const Tokenizer& tok, const std::string& repo);
void test_reference_goldens(const Tokenizer& tok, const std::string& dir);
void test_properties(const Tokenizer& tok);
void test_speed(const Tokenizer& tok, const std::string& repo, const std::string& dir);

}  // namespace fp4::text::test
