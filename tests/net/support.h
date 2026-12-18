// support.h - what the HTTP tests stand on: checks that count, a clock, a small blocking HTTP client on raw
// sockets (so that the tests decide every byte and every pause), and a way to run curl.exe and read its output.
#pragma once

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <psapi.h>
#else
// Linux: POSIX sockets under the Winsock names (linux/test_net.h), the clocks and /proc for the rest, curl for curl.exe
#include "linux/test_net.h"
#include "linux/win32_min.h"
#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
extern char** environ;
inline int DeleteFileA(const char* path) { return std::remove(path) == 0; }
#endif

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace t {

// ---- checks ----------------------------------------------------------------------------------------------------

inline std::atomic<int> g_checks{0};
inline std::atomic<int> g_failed{0};

inline bool fail_at(const char* file, int line, const char* what) {
    g_failed.fetch_add(1);
    const char* name = std::strrchr(file, '\\');
    std::printf("    FAILED %s:%d  %s\n", name != nullptr ? name + 1 : file, line, what);
    std::fflush(stdout);
    return false;
}

inline std::string show(std::string_view s) {
    std::string r = "\"";
    for (size_t i = 0; i < s.size() && i < 240; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        char esc[8];
        if (c == '\r') r += "\\r";
        else if (c == '\n') r += "\\n";
        else if (c < 0x20 || c >= 0x7f) r.append(esc, static_cast<size_t>(std::snprintf(esc, sizeof esc, "\\x%02x", c)));
        else r += static_cast<char>(c);
    }
    r += s.size() > 240 ? "\"..." : "\"";
    return r;
}
inline std::string show(const std::string& s) { return show(std::string_view(s)); }
inline std::string show(const char* s) { return show(std::string_view(s)); }
inline std::string show(long long v) { return std::to_string(v); }
inline std::string show(unsigned long long v) { return std::to_string(v); }
inline std::string show(int v) { return std::to_string(v); }
inline std::string show(unsigned v) { return std::to_string(v); }
inline std::string show(long v) { return std::to_string(v); }
inline std::string show(unsigned long v) { return std::to_string(v); }
inline std::string show(bool v) { return v ? "true" : "false"; }

template <class A, class B>
bool check_eq(const char* file, int line, const char* text, const A& a, const B& b) {
    g_checks.fetch_add(1);
    if (a == b) return true;
    fail_at(file, line, text);
    std::printf("      left:  %s\n      right: %s\n", show(a).c_str(), show(b).c_str());
    std::fflush(stdout);
    return false;
}

#define CHECK(cond) (t::g_checks.fetch_add(1), (cond) ? true : t::fail_at(__FILE__, __LINE__, #cond))
#define CHECK_EQ(a, b) t::check_eq(__FILE__, __LINE__, #a " == " #b, (a), (b))

// ---- time and numbers ------------------------------------------------------------------------------------------

#ifdef _WIN32
inline int64_t ticks() {
    LARGE_INTEGER v;
    QueryPerformanceCounter(&v);
    return v.QuadPart;
}
inline int64_t ticks_per_second() {
    static const int64_t f = [] {
        LARGE_INTEGER v;
        QueryPerformanceFrequency(&v);
        return v.QuadPart;
    }();
    return f;
}
#else
inline int64_t ticks() {   // nanoseconds
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}
inline int64_t ticks_per_second() { return 1000000000; }
#endif
inline double us_between(int64_t a, int64_t b) {
    return static_cast<double>(b - a) * 1e6 / static_cast<double>(ticks_per_second());
}
inline double ms_since(int64_t a) { return us_between(a, ticks()) / 1000.0; }
inline int64_t ticks_from_us(int64_t us) { return us * ticks_per_second() / 1000000; }

// Sleeps with the resolution of the high-resolution waitable timer (about half a millisecond), not of the 15.6 ms tick.
#ifndef _WIN32
inline void sleep_us(int64_t us) {   // Linux: nanosleep has that resolution already
    timespec ts{static_cast<time_t>(us / 1000000), static_cast<long>(us % 1000000) * 1000};
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
}
#else
inline void sleep_us(int64_t us) {
    thread_local HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* high resolution */, TIMER_ALL_ACCESS);
    if (timer == nullptr) {
        Sleep(static_cast<DWORD>((us + 999) / 1000));
        return;
    }
    LARGE_INTEGER due;
    due.QuadPart = -us * 10;
    SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
    WaitForSingleObject(timer, INFINITE);
}
#endif
inline void spin_until(int64_t tick) {
    while (ticks() < tick) YieldProcessor();
}

struct Dist {
    double best = 0, median = 0, p99 = 0, worst = 0;
    size_t n = 0;
};
inline Dist dist(std::vector<double> v) {
    Dist d;
    if (v.empty()) return d;
    std::sort(v.begin(), v.end());
    d.n = v.size();
    d.best = v.front();
    d.median = v[v.size() / 2];
    d.p99 = v[std::min(v.size() - 1, v.size() * 99 / 100)];
    d.worst = v.back();
    return d;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    uint32_t below(uint32_t n) { return static_cast<uint32_t>((next() >> 33) % n); }
};

inline uint64_t hash_bytes(const char* p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
    }
    for (; i < n; ++i) h = (h ^ static_cast<unsigned char>(p[i])) * 0x100000001B3ull;
    return h;
}

// How busy the machine is while something is timed here: other programs take cores, and with them the worst cases.
struct Load {
    uint64_t idle = 0, total = 0, own = 0;   // in 100 ns units
    int64_t at = 0;
#ifndef _WIN32
    // Linux: all cores' idle and total time from /proc/stat, this process's from getrusage
    static Load now() {
        Load l;
        const uint64_t unit = 10000000 / static_cast<uint64_t>(sysconf(_SC_CLK_TCK));
        if (std::FILE* f = std::fopen("/proc/stat", "r")) {
            unsigned long long v[8] = {};
            if (std::fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5],
                            &v[6], &v[7]) >= 4) {
                l.idle = (v[3] + v[4]) * unit;
                for (unsigned long long x : v) l.total += x * unit;
            }
            std::fclose(f);
        }
        rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        auto tv = [](const timeval& t) { return static_cast<uint64_t>(t.tv_sec) * 10000000 + static_cast<uint64_t>(t.tv_usec) * 10; };
        l.own = tv(ru.ru_utime) + tv(ru.ru_stime);
        l.at = ticks();
        return l;
    }
#else
    static uint64_t units(const FILETIME& f) { return (static_cast<uint64_t>(f.dwHighDateTime) << 32) | f.dwLowDateTime; }
    static Load now() {
        Load l;
        FILETIME idle_time, kernel, user, created, exited;
        GetSystemTimes(&idle_time, &kernel, &user);  // the kernel time includes the idle time
        l.idle = units(idle_time);
        l.total = units(kernel) + units(user);
        GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
        l.own = units(kernel) + units(user);
        l.at = ticks();
        return l;
    }
#endif
};
struct Cores {
    double own = 0;     // cores this process kept busy, on average
    double others = 0;  // cores all other processes kept busy
};
inline Cores cores_since(const Load& a) {
    const Load b = Load::now();
    const double wall = us_between(a.at, b.at) * 10;  // in the 100 ns units of the counters
    if (wall <= 0) return Cores{};
    const double busy = static_cast<double>((b.total - a.total) - (b.idle - a.idle));
    const double own = static_cast<double>(b.own - a.own);
    return Cores{own / wall, std::max(0.0, busy - own) / wall};
}

// Bytes of memory this process has committed.
#ifndef _WIN32
inline uint64_t committed_bytes() {   // Linux: the resident bytes (VmRSS): what the allocator gave back leaves them
    uint64_t kb = 0;
    if (std::FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (std::strncmp(line, "VmRSS:", 6) == 0) kb = std::strtoull(line + 6, nullptr, 10);
        std::fclose(f);
    }
    return kb << 10;
}
#else
inline uint64_t committed_bytes() {
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof counters;
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof counters);
    return counters.PrivateUsage;
}
#endif

// A line of a test's report. Tests that run beside others collect their lines and print them when they are done.
struct Out {
    std::string text;
    void line(const char* format, ...) {
        char buf[1024];
        va_list args;
        va_start(args, format);
        const int n = std::vsnprintf(buf, sizeof buf, format, args);
        va_end(args);
        text += "    ";
        text.append(buf, static_cast<size_t>(std::clamp(n, 0, static_cast<int>(sizeof buf) - 1)));
        text += "\n";
    }
};

inline std::string lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    return s;
}

// ---- the client ------------------------------------------------------------------------------------------------

struct Reply {
    int status = 0;
    std::vector<std::pair<std::string, std::string>> headers;  // names in lower case
    std::string body;

    bool has(std::string_view name) const {
        for (const auto& h : headers)
            if (h.first == name) return true;
        return false;
    }
    std::string header(std::string_view name) const {
        for (const auto& h : headers)
            if (h.first == name) return h.second;
        return std::string();
    }
};

// Not inheritable: curl.exe, started by these tests, must not hold copies of the tests' connections.
#ifdef _WIN32
inline SOCKET tcp_socket(int family) {
    return WSASocketW(family, SOCK_STREAM, IPPROTO_TCP, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
}
#else
inline SOCKET tcp_socket(int family) { return socket(family, SOCK_STREAM | SOCK_CLOEXEC, IPPROTO_TCP); }
#endif

struct Client {
    SOCKET s = INVALID_SOCKET;
    std::string buf;  // received, not yet used
    int err = 0;      // why more() last returned false: 0 for an orderly end, else the Winsock error

    Client() = default;
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;
    ~Client() { close(); }

    bool open(uint16_t port, bool v6 = false, DWORD recv_timeout_ms = 10000) {
        close();
        buf.clear();
        s = tcp_socket(v6 ? AF_INET6 : AF_INET);
        if (s == INVALID_SOCKET) return false;
        int r;
        if (v6) {
            sockaddr_in6 a{};
            a.sin6_family = AF_INET6;
            a.sin6_port = htons(port);
            a.sin6_addr = in6addr_loopback;
            r = connect(s, reinterpret_cast<const sockaddr*>(&a), sizeof a);
        } else {
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(port);
            a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            r = connect(s, reinterpret_cast<const sockaddr*>(&a), sizeof a);
        }
        if (r != 0) {
            close();
            return false;
        }
        const BOOL on = TRUE;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on), sizeof on);
        timeout(recv_timeout_ms);
        return true;
    }
#ifdef _WIN32
    void timeout(DWORD ms) { setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms); }
#else
    void timeout(DWORD ms) {
        const timeval tv{static_cast<time_t>(ms / 1000), static_cast<suseconds_t>(ms % 1000 * 1000)};
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    }
#endif

    bool send(std::string_view data) {
        while (!data.empty()) {
            const int n = ::send(s, data.data(), static_cast<int>(std::min<size_t>(data.size(), 1u << 20)), 0);
            if (n <= 0) return false;
            data.remove_prefix(static_cast<size_t>(n));
        }
        return true;
    }

    // One recv appended to buf. False at the end of the connection, on a reset and on a timeout.
    bool more() {
        char chunk[65536];
        const int n = recv(s, chunk, sizeof chunk, 0);
        if (n <= 0) {
            err = n < 0 ? WSAGetLastError() : 0;
            return false;
        }
        buf.append(chunk, static_cast<size_t>(n));
        return true;
    }

    // Status line and fields of the next response; the body stays in buf / on the wire.
    bool head(Reply& r) {
        r = Reply{};
        size_t end;
        while ((end = buf.find("\r\n\r\n")) == std::string::npos)
            if (!more()) return false;
        const std::string text = buf.substr(0, end + 2);
        buf.erase(0, end + 4);
        if (text.size() < 14 || text.compare(0, 7, "HTTP/1.") != 0 || text[8] != ' ') return false;
        r.status = std::atoi(text.c_str() + 9);
        size_t pos = text.find("\r\n") + 2;
        while (pos < text.size()) {
            const size_t eol = text.find("\r\n", pos);
            const std::string line = text.substr(pos, eol - pos);
            pos = eol + 2;
            const size_t colon = line.find(':');
            if (colon == std::string::npos) return false;
            size_t v = colon + 1;
            while (v < line.size() && line[v] == ' ') ++v;
            r.headers.emplace_back(lower(line.substr(0, colon)), line.substr(v));
        }
        return true;
    }

    // The next complete response. For the answer to a HEAD request say so: it has no body whatever its fields say.
    bool reply(Reply& r, bool to_head = false) {
        if (!head(r)) return false;
        if (to_head || r.status < 200 || r.status == 204 || r.status == 304) return true;
        if (lower(r.header("transfer-encoding")) == "chunked") {
            for (;;) {
                size_t eol;
                while ((eol = buf.find("\r\n")) == std::string::npos)
                    if (!more()) return false;
                const size_t n = static_cast<size_t>(std::strtoull(buf.c_str(), nullptr, 16));
                while (buf.size() < eol + 2 + n + 2)
                    if (!more()) return false;
                if (buf.compare(eol + 2 + n, 2, "\r\n") != 0) return false;
                r.body.append(buf, eol + 2, n);
                buf.erase(0, eol + 2 + n + 2);
                if (n == 0) return true;
            }
        }
        if (r.has("content-length")) {
            const size_t n = static_cast<size_t>(std::strtoull(r.header("content-length").c_str(), nullptr, 10));
            while (buf.size() < n)
                if (!more()) return false;
            r.body = buf.substr(0, n);
            buf.erase(0, n);
            return true;
        }
        while (more()) {}
        r.body = std::move(buf);
        buf.clear();
        return true;
    }

    // True if the server closes (or resets) the connection within the time without sending anything more.
    bool closed_within(DWORD ms) {
        if (!buf.empty()) return false;
        timeout(ms);
        char chunk[4096];
        const int n = recv(s, chunk, sizeof chunk, 0);
        if (n > 0) buf.append(chunk, static_cast<size_t>(n));
        const int e = n < 0 ? WSAGetLastError() : 0;
        return n == 0 || e == WSAECONNRESET || e == WSAECONNABORTED;
    }

    void half_close() { shutdown(s, SD_SEND); }
    void close() {
        if (s != INVALID_SOCKET) closesocket(s);
        s = INVALID_SOCKET;
    }
    // Closes with a reset instead of an orderly end.
    void reset() {
        const linger hard{1, 0};
        setsockopt(s, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&hard), sizeof hard);
        close();
    }
};

// True if a connection to the loopback port is accepted within the time. (Windows takes 2 s to refuse one.)
inline bool can_connect(uint16_t port, DWORD within_ms) {
    const SOCKET s = tcp_socket(AF_INET);
    u_long non_blocking = 1;
    ioctlsocket(s, FIONBIO, &non_blocking);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    connect(s, reinterpret_cast<const sockaddr*>(&a), sizeof a);
    fd_set writable;
    FD_ZERO(&writable);
    FD_SET(s, &writable);
    timeval tv{static_cast<long>(within_ms / 1000), static_cast<long>(within_ms % 1000 * 1000)};
#ifdef _WIN32
    const bool connected = select(0, nullptr, &writable, nullptr, &tv) == 1;
#else
    // Linux refuses at once: writable then means only that connect() has ended, so ask how
    int err = 0;
    socklen_t len = sizeof err;
    const bool connected = select(s + 1, nullptr, &writable, nullptr, &tv) == 1 &&
                           getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err == 0;
#endif
    closesocket(s);
    return connected;
}

// ---- curl ------------------------------------------------------------------------------------------------------

struct Piece {
    double at_ms;  // since the process was started
    std::string text;
};

// Runs a command line, gathers what it writes to stdout and stderr with the time each piece arrived, and returns
// its exit code (-1: could not start, -2: did not end in time and was killed).
#ifndef _WIN32
inline int run(const std::string& command, std::vector<Piece>& pieces, DWORD limit_ms = 20000) {   // Linux: /bin/sh -c
    pieces.clear();
    int fd[2];
    if (pipe2(fd, O_CLOEXEC) != 0) return -1;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fd[1], 1);
    posix_spawn_file_actions_adddup2(&fa, fd[1], 2);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    const char* argv[] = {"/bin/sh", "-c", command.c_str(), nullptr};
    pid_t pid = 0;
    const int64_t t0 = ticks();
    const int r = posix_spawn(&pid, "/bin/sh", &fa, nullptr, const_cast<char**>(argv), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fd[1]);
    if (r != 0) {
        close(fd[0]);
        return -1;
    }
    bool killed = false;
    for (;;) {
        const int64_t left = static_cast<int64_t>(limit_ms) - static_cast<int64_t>(ms_since(t0));
        pollfd p{fd[0], POLLIN, 0};
        if (left <= 0 || poll(&p, 1, static_cast<int>(left)) == 0) {   // a watchdog ends a curl that hangs
            kill(pid, SIGKILL);
            killed = true;
            break;
        }
        char chunk[16384];
        const ssize_t n = read(fd[0], chunk, sizeof chunk);
        if (n <= 0) break;   // the writing end has closed
        pieces.push_back(Piece{ms_since(t0), std::string(chunk, static_cast<size_t>(n))});
    }
    close(fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (killed) return -2;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
#else
inline int run(const std::string& command, std::vector<Piece>& pieces, DWORD limit_ms = 20000) {
    pieces.clear();
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr;
    HANDLE wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return -1;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    si.hStdInput = nullptr;
    PROCESS_INFORMATION pi{};
    std::string line = command;
    const int64_t t0 = ticks();
    // With the priority of this process: a child would otherwise start at normal priority.
    const DWORD flags = CREATE_NO_WINDOW | GetPriorityClass(GetCurrentProcess());
    if (!CreateProcessA(nullptr, line.data(), nullptr, nullptr, TRUE, flags, nullptr, nullptr, &si, &pi)) {
        CloseHandle(rd);
        CloseHandle(wr);
        return -1;
    }
    CloseHandle(wr);
    // A watchdog ends a curl that hangs, so that reading its output cannot hang either.
    HANDLE watchdog = nullptr;
    RegisterWaitForSingleObject(
        &watchdog, pi.hProcess,
        [](void* process, BOOLEAN timed_out) {
            if (timed_out) TerminateProcess(process, 99);
        },
        pi.hProcess, limit_ms, WT_EXECUTEONLYONCE);
    for (;;) {
        char chunk[16384];
        DWORD n = 0;
        if (!ReadFile(rd, chunk, sizeof chunk, &n, nullptr) || n == 0) break;  // the writing end has closed
        pieces.push_back(Piece{ms_since(t0), std::string(chunk, n)});
    }
    WaitForSingleObject(pi.hProcess, 5000);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    if (watchdog != nullptr) UnregisterWaitEx(watchdog, INVALID_HANDLE_VALUE);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(rd);
    return code == 99 ? -2 : static_cast<int>(code);
}
#endif

inline std::string joined(const std::vector<Piece>& pieces) {
    std::string all;
    for (const Piece& p : pieces) all += p.text;
    return all;
}

#ifdef _WIN32
inline std::string curl_path() {
    char dir[MAX_PATH];
    const UINT n = GetSystemDirectoryA(dir, sizeof dir);
    return std::string(dir, n) + "\\curl.exe";
}
inline constexpr const char* kNul = "NUL";   // curl -o to nowhere
#else
inline std::string curl_path() { return "/usr/bin/curl"; }
inline constexpr const char* kNul = "/dev/null";
#endif

}  // namespace t
