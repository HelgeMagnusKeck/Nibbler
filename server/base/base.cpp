// base.cpp - clocks, memory, random numbers and text cutting (base.h).
#include "server/base/base.h"

#ifdef _WIN32
#include <windows.h>

#include <bcrypt.h>
#include <psapi.h>
#else
#include "sdk/sys/linux.h"
#endif

#include <chrono>
#include <cmath>
#include <cstdio>

namespace nibbler {

double unix_now() noexcept {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

double mono_ms() noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint64_t process_ram() noexcept {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS m{};
    return GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof m) ? m.WorkingSetSize : 0;
#else
    std::FILE* f = std::fopen("/proc/self/status", "re");
    if (!f) return 0;
    unsigned long long kib = 0;
    for (char line[256]; std::fgets(line, sizeof line, f);)
        if (std::sscanf(line, "RssAnon: %llu", &kib) == 1) break;
    std::fclose(f);
    return kib * 1024;
#endif
}

uint64_t random_u64() noexcept {
    uint64_t v = 0;
#ifdef _WIN32
    const bool ok = BCryptGenRandom(nullptr, reinterpret_cast<PUCHAR>(&v), sizeof v, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#else
    const bool ok = sys::random_bytes(&v, sizeof v);
#endif
    // Never expected to fail; the clock at least gives another number every time.
    if (!ok) v = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) * 0x9E3779B97F4A7C15ull;
    return v;
}

std::string random_hex(int digits) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(static_cast<size_t>(digits));
    while (static_cast<int>(s.size()) < digits) {
        uint64_t v = random_u64();
        for (int i = 0; i < 16 && static_cast<int>(s.size()) < digits; ++i, v >>= 4) s += kHex[v & 15];
    }
    return s;
}

double round_to(double x, int decimals) noexcept {
    static constexpr double kScale[] = {1, 10, 100, 1000, 1e4, 1e5, 1e6, 1e7, 1e8};
    const double s = kScale[decimals < 0 ? 0 : (decimals > 8 ? 8 : decimals)];
    return std::round(x * s) / s;
}

bool cut_chars(std::string& text, size_t max_chars) {
    if (text.size() <= max_chars) return false;   // no text has more characters than bytes
    size_t chars = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xC0) == 0x80) continue;   // inside a character
        if (chars++ == max_chars) {
            text.resize(i);
            return true;
        }
    }
    return false;
}

}  // namespace nibbler
