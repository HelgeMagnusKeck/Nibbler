// json_tests.cpp - the test program of the JSON component (src/json): conformance cases, the differential test
// against Python's json module, robustness against arbitrary bytes, and the speed measurements.
// usage: json_tests [conformance] [differential] [robustness] [attack] [speed]     no argument: all five
// Prints what it checked and exits with 0 when everything holds, with 1 otherwise.
#include "tests/json/check.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "linux/win32_min.h"
#include <sys/mman.h>
#include <csignal>
#include <cstdint>
#include <algorithm>
#include <vector>
#endif

#include <cstdlib>
#include <cstring>
#include <vector>

namespace test {

std::string printable(std::string_view text, size_t limit) {
    std::string line;
    for (size_t i = 0; i < text.size() && i < limit; ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c >= 0x20 && c < 0x7F && c != '\\') {
            line += static_cast<char>(c);
        } else {
            char hex[8];
            std::snprintf(hex, sizeof hex, "\\x%02x", c);
            line += hex;
        }
    }
    if (text.size() > limit) line += "... (" + std::to_string(text.size()) + " bytes)";
    return line;
}

void report_failure(const char* file, int line, const char* what) {
    if (++counters.failures <= 20) {
        const char* name = std::strrchr(file, '\\');
        if (name == nullptr) name = std::strrchr(file, '/');
        std::printf("  FAILED %s:%d  %s\n      while: %s\n", name != nullptr ? name + 1 : file, line, what, context);
    }
}

bool check_text(std::string_view got, std::string_view expected, const char* file, int line, const char* what) {
    ++counters.checks;
    if (got == expected) return true;
    report_failure(file, line, what);
    if (counters.failures <= 20) {
        size_t same = 0;
        while (same < got.size() && same < expected.size() && got[same] == expected[same]) ++same;
        const size_t from = same > 40 ? same - 40 : 0;
        std::printf("      first difference at byte %zu\n      got      %s\n      expected %s\n", same,
                    printable(got.substr(from)).c_str(), printable(expected.substr(from)).c_str());
    }
    return false;
}

void append_utf8(std::string& text, unsigned code) {
    if (code < 0x80) {
        text += static_cast<char>(code);
    } else if (code < 0x800) {
        text += static_cast<char>(0xC0 | code >> 6);
        text += static_cast<char>(0x80 | (code & 0x3F));
    } else if (code < 0x10000) {
        text += static_cast<char>(0xE0 | code >> 12);
        text += static_cast<char>(0x80 | (code >> 6 & 0x3F));
        text += static_cast<char>(0x80 | (code & 0x3F));
    } else {
        text += static_cast<char>(0xF0 | code >> 18);
        text += static_cast<char>(0x80 | (code >> 12 & 0x3F));
        text += static_cast<char>(0x80 | (code >> 6 & 0x3F));
        text += static_cast<char>(0x80 | (code & 0x3F));
    }
}

std::string random_text(Random& random, size_t length, bool valid_utf8) {
    static constexpr unsigned corners[] = {0,      1,      0x1F,   0x20,   '"',    '\\',    '/',     0x7E,    0x7F,
                                           0x80,   0x7FF,  0x800,  0xD7FF, 0xE000, 0xFFFD,  0xFFFF,  0x10000, 0x10FFFF,
                                           0x2028, 0x2029, 0xE9,   0x4E2D, '\n',   '\t',    '\r',    '\b',    '\f'};
    std::string text;
    for (size_t i = 0; i < length; ++i) {
        const size_t kind = random.below(20);
        if (kind < 12) text += static_cast<char>('a' + random.below(26));
        else if (kind < 16) append_utf8(text, corners[random.below(std::size(corners))]);
        else if (kind < 17) append_utf8(text, static_cast<unsigned>(random.below(0x20)));
        else if (kind < 18) append_utf8(text, static_cast<unsigned>(0x80 + random.below(0xD000)));
        else if (kind < 19) append_utf8(text, static_cast<unsigned>(0x10000 + random.below(0x100000)));
        else if (valid_utf8) text += ' ';
        else text += static_cast<char>(random.below(256));   // any byte: mostly broken UTF-8
    }
    return text;
}

#ifdef _WIN32
Guarded::Guarded(size_t capacity) {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    const size_t page = info.dwPageSize;
    const size_t body = (capacity / page + 1) * page;
    base_ = static_cast<char*>(VirtualAlloc(nullptr, body + 2 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    DWORD before = 0;
    if (base_ == nullptr || !VirtualProtect(base_, page, PAGE_NOACCESS, &before) ||
        !VirtualProtect(base_ + page + body, page, PAGE_NOACCESS, &before)) {
        std::printf("cannot set up guarded memory\n");
        std::exit(1);
    }
    begin_ = base_ + page;
    end_ = begin_ + body;
    capacity_ = body;
}

Guarded::~Guarded() { VirtualFree(base_, 0, MEM_RELEASE); }

#else
Guarded::Guarded(size_t capacity) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t body = (capacity / page + 1) * page;
    void* p = mmap(nullptr, body + 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    base_ = p == MAP_FAILED ? nullptr : static_cast<char*>(p);
    if (base_ == nullptr || mprotect(base_, page, PROT_NONE) != 0 || mprotect(base_ + page + body, page, PROT_NONE) != 0) {
        std::printf("cannot set up guarded memory\n");
        std::exit(1);
    }
    begin_ = base_ + page;
    end_ = begin_ + body;
    capacity_ = body;
}

Guarded::~Guarded() { munmap(base_, capacity_ + 2 * static_cast<size_t>(sysconf(_SC_PAGESIZE))); }

#endif
std::string_view Guarded::place(std::string_view text) const {
    char* const at = tail(text.size());
    std::memcpy(at, text.data(), text.size());
    return {at, text.size()};
}

#ifdef _WIN32
unsigned use_cores(bool fast) {
    ULONG length = 0;
    GetSystemCpuSetInformation(nullptr, 0, &length, GetCurrentProcess(), 0);
    if (length == 0) return 0;
    std::vector<unsigned char> buffer(length);
    if (!GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()), length, &length,
                                    GetCurrentProcess(), 0)) {
        return 0;
    }
    // Windows numbers the kinds of cores by efficiency class: the higher, the faster.
    const auto each = [&](auto&& f) {
        for (ULONG at = 0; at < length;) {
            const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + at);
            if (info->Type == CpuSetInformation) f(info->CpuSet);
            at += info->Size;
        }
    };
    unsigned lowest = 255, highest = 0;
    each([&](const auto& cpu) {
        lowest = cpu.EfficiencyClass < lowest ? cpu.EfficiencyClass : lowest;
        highest = cpu.EfficiencyClass > highest ? cpu.EfficiencyClass : highest;
    });
    if (lowest >= highest) return 0;
    std::vector<ULONG> ids;
    each([&](const auto& cpu) {
        if (cpu.EfficiencyClass == (fast ? highest : lowest)) ids.push_back(cpu.Id);
    });
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), ids.data(), static_cast<ULONG>(ids.size()))) return 0;
    SwitchToThread();   // the choice takes effect when the thread is scheduled next
    return static_cast<unsigned>(ids.size());
}

void use_all_cores() { SetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0); }

namespace {
LONG WINAPI on_fault(EXCEPTION_POINTERS* info) {
    std::printf("\nFAULT 0x%08lx at address %p\n   while: %s\n   input: %s\n", info->ExceptionRecord->ExceptionCode,
                info->ExceptionRecord->ExceptionAddress, context, printable(input, 400).c_str());
    std::fflush(stdout);
    TerminateProcess(GetCurrentProcess(), 1);
    return EXCEPTION_EXECUTE_HANDLER;
}
}  // namespace

void install_crash_handler() {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    SetUnhandledExceptionFilter(on_fault);
}

#else
// Linux: the kinds of cores by cpu_capacity (GB10: Cortex-X925 and Cortex-A725), hard affinity.
static cpu_set_t g_all_cores;
static bool g_all_saved = false;
unsigned use_cores(bool fast) {
    const int n = static_cast<int>(sysconf(_SC_NPROCESSORS_CONF));
    if (!g_all_saved) pthread_getaffinity_np(pthread_self(), sizeof g_all_cores, &g_all_cores), g_all_saved = true;
    std::vector<int> cap(static_cast<size_t>(n), -1);
    int lowest = INT32_MAX, highest = -1;
    for (int c = 0; c < n; ++c) {
        if (!CPU_ISSET(c, &g_all_cores)) continue;
        std::FILE* f = std::fopen(("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity").c_str(), "r");
        int v = 1024;
        if (f) {
            if (std::fscanf(f, "%d", &v) != 1) v = 1024;
            std::fclose(f);
        }
        cap[static_cast<size_t>(c)] = v;
        lowest = std::min(lowest, v), highest = std::max(highest, v);
    }
    if (lowest >= highest) return 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    unsigned count = 0;
    for (int c = 0; c < n; ++c)
        if (cap[static_cast<size_t>(c)] == (fast ? highest : lowest)) CPU_SET(c, &set), ++count;
    if (pthread_setaffinity_np(pthread_self(), sizeof set, &set) != 0) return 0;
    sched_yield();
    return count;
}

void use_all_cores() {
    if (g_all_saved) pthread_setaffinity_np(pthread_self(), sizeof g_all_cores, &g_all_cores);
}

namespace {
void on_fault(int sig) {
    std::printf("\nFAULT signal %d\n   while: %s\n   input: %s\n", sig, context, printable(input, 400).c_str());
    std::fflush(stdout);
    _exit(1);
}
}  // namespace

void install_crash_handler() {
    std::signal(SIGSEGV, on_fault);
    std::signal(SIGBUS, on_fault);
    std::signal(SIGILL, on_fault);
    std::signal(SIGFPE, on_fault);
}

#endif

}  // namespace test

int main(int argc, char** argv) {
    test::install_crash_handler();
    std::setvbuf(stdout, nullptr, _IOFBF, 1 << 16);
    const auto wanted = [&](const char* part) {
        if (argc < 2) return true;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], part) == 0) return true;
        }
        return false;
    };
    const auto start = std::chrono::steady_clock::now();
    bool fast_enough = true;
    if (wanted("conformance")) test_conformance();
    std::fflush(stdout);
    if (wanted("differential")) test_differential(FP4_JSON_TEST_DIR "/cases.bin");
    std::fflush(stdout);
    if (wanted("robustness")) test_robustness();
    std::fflush(stdout);
    if (wanted("attack")) test_attack();
    std::fflush(stdout);
    if (wanted("speed")) fast_enough = test_speed();

    const bool passed = test::counters.failures == 0 && fast_enough;
    std::printf("\n%s: %zu checks, %zu failed%s, %.1f s\n", passed ? "PASSED" : "FAILED", test::counters.checks,
                test::counters.failures, fast_enough ? "" : ", a speed below its target", test::seconds_since(start));
    return passed ? 0 : 1;
}
