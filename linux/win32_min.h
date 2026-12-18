// win32_min.h - Linux port: POSIX/Linux versions of the small Win32 calls the sources use (sleeps, yields,
// WaitOnAddress via futex). Included in place of <windows.h> where only these are needed. The larger subsystems
// (file reads, sockets, HTTP fetch, processes) are ported in their own files.
#pragma once
#ifndef _WIN32
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

using DWORD = uint32_t;
using BOOL = int;
#ifndef TRUE
#define TRUE 1
#define FALSE 0
#endif
#ifndef INFINITE
#define INFINITE 0xFFFFFFFFu
#endif

inline void Sleep(DWORD ms) {
    timespec ts{static_cast<time_t>(ms / 1000), static_cast<long>(ms % 1000) * 1000000L};
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
}
inline BOOL SwitchToThread() { return sched_yield() == 0; }
inline void YieldProcessor() {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}
inline DWORD GetCurrentProcessId() { return static_cast<DWORD>(getpid()); }
inline DWORD GetTickCount() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<DWORD>(ts.tv_sec * 1000ull + ts.tv_nsec / 1000000);
}
inline unsigned long long GetTickCount64() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000ull + ts.tv_nsec / 1000000;
}

// WaitOnAddress / WakeByAddress* for 4-byte words (futex, process-private). Returns like Win32: TRUE when woken (or
// the value already differed), FALSE on timeout.
inline BOOL WaitOnAddress(volatile void* address, void* compare, size_t size, DWORD ms) {
    if (size != 4) return 0;
    uint32_t expect;
    std::memcpy(&expect, compare, 4);
    timespec ts{}, *tp = nullptr;
    if (ms != INFINITE) ts = {static_cast<time_t>(ms / 1000), static_cast<long>(ms % 1000) * 1000000L}, tp = &ts;
    const long r = syscall(SYS_futex, const_cast<void*>(address), FUTEX_WAIT_PRIVATE, expect, tp, nullptr, 0);
    return !(r != 0 && errno == ETIMEDOUT);
}
inline void WakeByAddressAll(void* address) { syscall(SYS_futex, address, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0); }
inline void WakeByAddressSingle(void* address) { syscall(SYS_futex, address, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0); }
#endif

#ifndef _WIN32
// Win32 events (CreateEventW/SetEvent/WaitForSingleObject) with a mutex and a condition variable, for the few places
// that use an event as a wake-up signal. HANDLE here is only ever such an event.
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <pthread.h>

struct Win32Event {
    std::mutex m;
    std::condition_variable cv;
    bool set = false;
    bool manual = false;
};
using HANDLE = void*;
#ifndef WAIT_OBJECT_0
#define WAIT_OBJECT_0 0u
#define WAIT_TIMEOUT 258u
#endif
inline HANDLE CreateEventW(void*, BOOL manual, BOOL initial, const wchar_t*) {
    auto* e = new Win32Event();
    e->manual = manual != 0;
    e->set = initial != 0;
    return e;
}
inline BOOL SetEvent(HANDLE h) {
    auto* e = static_cast<Win32Event*>(h);
    {
        std::lock_guard l(e->m);
        e->set = true;
    }
    if (e->manual) e->cv.notify_all();
    else e->cv.notify_one();
    return 1;
}
inline BOOL ResetEvent(HANDLE h) {
    auto* e = static_cast<Win32Event*>(h);
    std::lock_guard l(e->m);
    e->set = false;
    return 1;
}
// Waits up to `us` microseconds (negative: no limit). WAIT_OBJECT_0 or WAIT_TIMEOUT.
inline DWORD wait_event_us(HANDLE h, double us) {
    auto* e = static_cast<Win32Event*>(h);
    std::unique_lock l(e->m);
    const auto ready = [e] { return e->set; };
    if (us < 0) e->cv.wait(l, ready);
    else if (!e->cv.wait_for(l, std::chrono::duration<double, std::micro>(us), ready)) return WAIT_TIMEOUT;
    if (!e->manual) e->set = false;
    return WAIT_OBJECT_0;
}
inline DWORD WaitForSingleObject(HANDLE h, DWORD ms) { return wait_event_us(h, ms == INFINITE ? -1.0 : ms * 1000.0); }
inline BOOL CloseHandle(HANDLE h) {
    delete static_cast<Win32Event*>(h);
    return 1;
}
// Thread names: Linux takes 15 bytes of ASCII.
inline pthread_t GetCurrentThread() { return pthread_self(); }
inline long SetThreadDescription(pthread_t t, const wchar_t* name) {
    char n[16];
    size_t i = 0;
    for (; name[i] && i < 15; ++i) n[i] = static_cast<char>(name[i]);
    n[i] = '\0';
    pthread_setname_np(t, n);
    return 0;
}
#endif
