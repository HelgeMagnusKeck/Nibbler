// memplan_tests.cpp - the start's memory plan (src/engine/memplan.h) on made-up machines, CPU only: the auto KV pool
// (grows with the share, gives way when it is short, keeps a set size), the auto snapshot pool against the free RAM
// and the GPU's shared segment, the refusals and their advice (the NVIDIA app's share, with the numbers), the caps a
// retry sets, and which start errors count as out of memory. The machines: this one (64 GiB share), a 32 GiB share,
// and a 128 GB machine of the same class whose start failed with a 96 GiB and then an 80 GiB share (2026-12-18).
// And unified memory (SystemMemory::unified, the DGX Spark under Linux): a 128 GB machine with enough free memory,
// too little, and the borderline, where the block and the pinned memory are planned out of one free figure.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

#include "src/engine/memplan.h"

namespace {

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok && ++g_fails <= 40) std::printf("  FAIL %s\n", what);
    return ok;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

using namespace fp4;
using namespace fp4::engine;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kMiB = 1024.0 * 1024.0;
uint64_t gib(double g) { return static_cast<uint64_t>(g * kGiB); }

// What the server needs with its defaults (192K context, 8 slots, BF16 pages), from its start-up lines: a block of
// ~24.9 GiB without the pool (28.69 GiB with a 3.75 GiB pool, 2026-12-11), 21,760 B per token, the plan's pinned
// tables 20.33 GiB, the loader's ring, the token history and the small regions, ~77 MB per snapshot.
PoolAsk server_defaults() {
    PoolAsk a;
    a.device_fixed = 24.9 * kGiB;
    a.page_cost = 21760.0 * 256;
    a.pinned_tables = 20.33 * kGiB;
    a.pinned_buffers = 96 * kMiB + 8.0 * 196608 * 4 + 64 * kMiB;
    a.snapshot_bytes = 76.8 * kMiB;
    return a;
}

// This machine (2026-12-18, DXGI and the counters): 64 GiB share, Windows 62.48 GiB, shared segment 46.48 GiB; the
// vision tower (1.6 GiB) and the display are in the share's use.
SystemMemory surface64() {
    SystemMemory m;
    m.share = 68704796672ull;
    m.share_used = gib(2.8);
    m.shared_segment = 49905668096ull;
    m.shared_used = gib(0.11);
    m.ram_total = gib(62.48);
    m.ram_free = gib(50.0);
    m.ram_installed = gib(128);
    return m;
}

// The reporting machine with a 96 GiB share: Windows 30.5 GiB, 17.5 free; its shared segment was not reported. Half
// of Windows' RAM is what Windows gives an adapter by default, and it fits what was seen at 80 GiB (below).
SystemMemory share96(bool segment) {
    SystemMemory m;
    m.share = gib(95.99);
    m.share_used = gib(3.0);
    m.shared_segment = segment ? gib(30.5 / 2) : 0;
    m.shared_used = gib(0.1);
    m.ram_total = gib(30.5);
    m.ram_free = gib(17.5);
    m.ram_installed = gib(128);
    return m;
}

// The same machine with the share lowered to 79.99 GiB: Windows 46.5 GiB. The defaults (64 snapshots) failed with
// "out of memory" at the first kernel after the pinned allocations, a fixed kv_gib (32 snapshots) ran.
SystemMemory share80(double segment_fraction) {
    SystemMemory m;
    m.share = gib(79.99);
    m.share_used = gib(3.0);
    m.shared_segment = gib(46.5 * segment_fraction);
    m.shared_used = gib(0.1);
    m.ram_total = gib(46.5);
    m.ram_free = gib(38.0);
    m.ram_installed = gib(128);
    return m;
}

void test_this_machine() {
    std::printf("this machine, 64 GiB share\n");
    const PoolPlan p = plan_pool(surface64(), server_defaults());
    std::printf("  %s\n", p.why.c_str());
    expect(p.ok, "64 GiB share: the defaults fit");
    expect(p.kv_auto && std::abs(p.kv_gib - kKvAutoMaxGiB) < 1e-9, "64 GiB share: the auto pool takes its 16 GiB");
    expect(p.snapshots == kSnapAutoLarge, "64 GiB share: 64 snapshots (the pool grew, room to spare)");
    expect(p.advice_text.empty(), "64 GiB share: no advice");
    expect(p.advice.min_gb == 32 && p.advice.max_gb >= 64, "64 GiB share: within the share range (32 GB the least: the "
                                                           "auto pool at its floor)");
    expect(has(p.why, "auto"), "the log line says auto");
}

void test_share32() {
    std::printf("32 GiB share with the vision tower\n");
    SystemMemory m = surface64();
    m.share = gib(31.99);
    m.share_used = gib(3.0);
    m.ram_total = gib(94.47), m.ram_free = gib(80), m.shared_segment = gib(75.58);
    const PoolPlan p = plan_pool(m, server_defaults());
    std::printf("  %s\n", p.why.c_str());
    expect(p.ok, "32 GiB share: fits");
    expect(p.kv_gib < kKvAutoMinGiB && p.kv_gib >= kKvAutoFloorGiB, "32 GiB share: the pool gives way below 4 GiB");
    expect(p.snapshots == kSnapAuto, "32 GiB share: 32 snapshots (the pool did not grow)");
    expect(p.device_bytes <= p.free_share, "32 GiB share: the block fits the free share");
}

void test_share96() {
    std::printf("128 GB machine, 96 GiB share\n");
    PoolPlan p = plan_pool(share96(true), server_defaults());
    std::printf("  %s\n  error: %s\n", p.why.c_str(), p.error.c_str());
    expect(!p.ok, "96 GiB share: refused");
    expect(has(p.error, "the GPU can map only"), "96 GiB share: the shared segment is named as the limit");
    expect(p.advice.max_gb == 80, "96 GiB share: at most 80 GB (the segment needs ~48 GiB of Windows RAM)");
    expect(has(p.error, "at most 80 GB") && has(p.error, "62 %") && has(p.error, "NVIDIA app > System > Advanced > GPU memory"),
           "96 GiB share: the advice gives the NVIDIA app's setting, 80 GB and 62 %");
    expect(has(p.error, "Task Manager"), "96 GiB share: the advice says how to check the share Windows applied");
    expect(has(p.error, "keeps 22.9 GiB"), "96 GiB share: the need of the default snapshot pool, not of the smallest");
    // without a shared segment figure: the free RAM alone, as the report's message (17.5 of 30.5 free)
    p = plan_pool(share96(false), server_defaults());
    std::printf("  error: %s\n", p.error.c_str());
    expect(!p.ok && has(p.error, "not enough free memory (RAM)") && has(p.error, "17.5 GiB of the 30.5 GiB"),
           "96 GiB share, no segment figure: the free-RAM message with the numbers");
    expect(has(p.error, "Close other programs") && has(p.error, "If that is not enough: give the GPU a smaller memory share"),
           "96 GiB share, no segment figure: close programs, then the smaller share");
    expect(p.advice.max_gb >= 85 && p.advice.max_gb <= 92, "96 GiB share, no segment figure: the RAM alone allows ~90 GB");
}

void test_share80() {
    std::printf("128 GB machine, 80 GiB share\n");
    // a shared segment of half of Windows' RAM: 64 snapshots would not leave the room, 32 fit (as the report found)
    PoolPlan p = plan_pool(share80(0.5), server_defaults());
    std::printf("  %s\n", p.why.c_str());
    expect(p.ok, "80 GiB share, half: fits");
    expect(std::abs(p.kv_gib - kKvAutoMaxGiB) < 1e-9, "80 GiB share, half: 16 GiB pool");
    expect(p.snapshots == kSnapAuto, "80 GiB share, half: 32 snapshots, not 64");
    expect(p.pinned_bytes <= p.pinned_room, "80 GiB share, half: the pinned total fits the segment");
    expect(p.advice_text.empty(), "80 GiB share, half: the share is within the range, no advice");
    // a set kv_gib, as the report's work-around: 32 snapshots
    PoolAsk set = server_defaults();
    set.kv_gib = 12;
    p = plan_pool(share80(0.5), set);
    expect(p.ok && !p.kv_auto && std::abs(p.kv_gib - 12) < 1e-9 && p.snapshots == kSnapAuto, "kv_gib 12: as set, 32 snapshots");
    // a segment of three quarters (as this machine has): 64 fit
    p = plan_pool(share80(0.744), server_defaults());
    expect(p.ok && p.snapshots == kSnapAutoLarge, "80 GiB share, three quarters: 64 snapshots");
    // little free RAM: fewer snapshots rather than a refusal
    SystemMemory tight = share80(0.5);
    tight.ram_free = gib(21.8);
    p = plan_pool(tight, server_defaults());
    std::printf("  tight: %s\n", p.why.c_str());
    expect(p.ok && p.snapshots < kSnapAuto && p.snapshots >= kSnapAutoMin, "tight RAM: fewer snapshots, still a start");
    // set snapshots that do not fit: refused, no shrinking
    PoolAsk many = server_defaults();
    many.snapshots = 64;
    p = plan_pool(share80(0.5), many);
    expect(!p.ok && p.snapshots == 64 && has(p.error, "the GPU can map only"), "64 snapshots as set: refused with the reason");
}

void test_retry_caps() {
    std::printf("caps of a retry\n");
    PoolAsk a = server_defaults();
    a.kv_auto_max = 8;
    a.snapshots_auto_max = 32;
    PoolPlan p = plan_pool(surface64(), a);
    expect(p.ok && std::abs(p.kv_gib - 8) < 1e-9 && p.snapshots == 32, "caps 8 GiB / 32: kept");
    a.kv_auto_max = 4;
    a.snapshots_auto_max = 16;
    p = plan_pool(surface64(), a);
    expect(p.ok && std::abs(p.kv_gib - 4) < 1e-9 && p.snapshots == 16, "caps 4 GiB / 16: kept");
    expect(has(p.why, "at most 4.0 GiB"), "the log line names the cap");
}

void test_device() {
    std::printf("the share held by another program\n");
    SystemMemory m = surface64();
    m.share = gib(31.99);
    m.share_used = gib(10);
    const PoolPlan p = plan_pool(m, server_defaults());
    std::printf("  error: %s\n", p.error.c_str());
    expect(!p.ok && has(p.error, "not enough GPU memory") && has(p.error, "Close the other programs that use the GPU"),
           "share in use elsewhere: the GPU message, close the others");
    // Core::plan's view: the vision tower not yet allocated counts through device_before
    PoolAsk a = server_defaults();
    a.device_before = 1.6 * kGiB;
    SystemMemory idle = surface64();
    idle.share_used = gib(1.2);
    const PoolPlan q = plan_pool(idle, a);
    const PoolPlan r = plan_pool(surface64(), server_defaults());
    expect(std::abs(q.free_share - r.free_share) < 1e6, "device_before counts like memory already in use");
}

void test_unknowns() {
    std::printf("no RAM or segment figures\n");
    SystemMemory m = surface64();
    m.ram_free = 0, m.shared_segment = 0;
    const PoolPlan p = plan_pool(m, server_defaults());
    expect(p.ok && p.snapshots == kSnapAutoLarge, "unknown limits: no test, the start decides");
}

void test_advice() {
    std::printf("the share advice\n");
    SystemMemory small = surface64();
    small.ram_installed = gib(64), small.share = gib(32), small.ram_total = gib(31), small.ram_free = gib(25);
    small.shared_segment = gib(15.5);
    const ShareAdvice s = share_advice(small, 29 * kGiB, 22.9 * kGiB);
    const std::string t = share_advice_text(small, s);
    std::printf("  %s\n", t.c_str());
    expect(s.max_gb < s.min_gb && has(t, "too little memory"), "64 GB machine: too little memory for both");
    SystemMemory low = surface64();
    low.share = gib(24);
    const ShareAdvice l = share_advice(low, 29 * kGiB, 22.9 * kGiB);
    expect(has(share_advice_text(low, l), "larger memory share") && l.min_gb == 32, "a 24 GiB share: at least 32 GB");
}

// A 128 GB machine with unified memory as gpu::system_memory() fills it on Linux (system_memory.h): the share is all
// the memory, its use is what is not available, no shared segment. 120 GiB of MemTotal is made up (what the system
// keeps of the 128 GB was not measured here); `free_gib` is MemAvailable.
SystemMemory unified128(double free_gib) {
    SystemMemory m;
    m.unified = true;
    m.share = m.ram_total = m.ram_installed = gib(120);
    m.ram_free = gib(free_gib);
    m.share_used = m.ram_total - m.ram_free;
    return m;
}

void test_unified() {
    std::printf("unified memory, 128 GB\n");
    const PoolAsk a = server_defaults();
    const double tables_buffers = a.pinned_tables + a.pinned_buffers;
    const double pinned32 = tables_buffers + 32 * a.snapshot_bytes;   // 22.89 GiB
    auto fits_free = [](const PoolPlan& p, double free_gib) { return p.device_bytes + p.pinned_bytes <= free_gib * kGiB; };

    // enough: both pools at their most, like this machine with a 64 GiB share
    PoolPlan p = plan_pool(unified128(110), a);
    std::printf("  %s\n", p.why.c_str());
    expect(p.ok, "110 GiB free: the defaults fit");
    expect(std::abs(p.kv_gib - kKvAutoMaxGiB) < 1e-9 && p.snapshots == kSnapAutoLarge, "110 GiB free: 16 GiB pool, 64 snapshots");
    expect(fits_free(p, 110), "110 GiB free: block + pinned within the free memory");
    expect(has(p.why, "unified memory") && !has(p.why, "share"), "the log line says unified and names no share");
    expect(p.advice_text.empty() && p.advice.min_gb == 0 && p.advice.max_gb == 0, "unified: no share advice, no share range");
    expect(std::abs(p.advice.installed_gib - 120) < 1e-9, "unified: the advice's memory is the machine's");

    // The reason for the rule: 45 GiB free hold the block (40.9 GiB with a 16 GiB pool) and hold the pinned memory
    // (25.3 GiB), but not both. Counted apart, as a machine with a share is, the plan would pass and the start fail.
    SystemMemory apart = unified128(45);
    apart.unified = false;
    p = plan_pool(apart, a);
    expect(p.ok && !fits_free(p, 45), "45 GiB free counted apart: passes, though block + pinned exceed the free memory");
    p = plan_pool(unified128(45), a);
    std::printf("  45 GiB free: %s\n", p.error.c_str());
    expect(!p.ok, "45 GiB free, unified: refused");
    expect(has(p.error, "not enough free memory for the model") && has(p.error, "45.0 GiB of this machine's 120.0 GiB"),
           "too little: one sentence with the free and the whole memory");
    expect(has(p.error, "for the GPU") && has(p.error, "of pinned memory") && has(p.error, "22.9 GiB"),
           "too little: both needs are named, the pinned one with the default snapshot pool");
    expect(has(p.error, "other programs hold 75.0 GiB") && has(p.error, "Close other programs"),
           "too little: what the others hold, and what to do");
    expect(!has(p.error, "NVIDIA app") && !has(p.error, "Windows") && !has(p.error, "share") && !has(p.error, "Task Manager"),
           "too little: no word of a share, the NVIDIA app or Windows");
    expect(!memory_failure(p.error), "the plan's refusal is final (no retry)");

    // in between: the KV pool gives way step by step, the pinned memory keeps its 32 snapshots
    p = plan_pool(unified128(60), a);   // 60 - 22.89 pinned = 37.11 for the block: 2.21 above a 4 GiB pool + reserve
    std::printf("  60 GiB free: %s\n", p.why.c_str());
    expect(p.ok && p.kv_gib > 6.1 && p.kv_gib < 6.3, "60 GiB free: the pool grows by what is free above the reserve (6.2 GiB)");
    expect(p.snapshots == kSnapAuto && has(p.why, "64 would leave less than"), "60 GiB free: 32 snapshots, 64 would leave too little");
    expect(fits_free(p, 60), "60 GiB free: block + pinned within the free memory");
    p = plan_pool(unified128(53), a);
    expect(p.ok && std::abs(p.kv_gib - kKvAutoMinGiB) < 1e-9 && p.snapshots == kSnapAuto && fits_free(p, 53),
           "53 GiB free: the 4 GiB minimum, 32 snapshots");
    p = plan_pool(unified128(50), a);
    std::printf("  50 GiB free: %s\n", p.why.c_str());
    expect(p.ok && p.kv_gib < kKvAutoMinGiB && p.kv_gib >= kKvAutoFloorGiB && fits_free(p, 50),
           "50 GiB free: the pool gives way below 4 GiB");
    expect(has(p.why, "the free memory is") && p.snapshots == kSnapAuto, "50 GiB free: the line says the memory is short");

    // the borderline: the block with the pool at its 1 GiB floor (25.9 GiB) beside the pinned 22.89 GiB = 48.79 GiB
    const double least = (a.device_fixed + pinned32) / kGiB + kKvAutoFloorGiB;
    p = plan_pool(unified128(least + 0.05), a);
    expect(p.ok && p.kv_gib < kKvAutoFloorGiB + 0.01 && p.snapshots == kSnapAuto && fits_free(p, least + 0.05),
           "just above the least: starts with the pool at its floor");
    p = plan_pool(unified128(least - 0.05), a);
    expect(!p.ok && has(p.error, "not enough free memory for the model"), "just below the least: refused");
    // every free figure in steps of 0.25 GiB: a plan that passes fits the free memory, and it passes from the least on
    bool sound = true, edge = true;
    for (double f = 20; f <= 119; f += 0.25) {
        const PoolPlan q = plan_pool(unified128(f), a);
        sound = sound && (!q.ok || fits_free(q, f));
        edge = edge && (q.ok == (f >= least));
    }
    expect(sound, "any free memory: a plan that passes keeps block + pinned within it");
    expect(edge, "any free memory: refused below the least (48.79 GiB), a start from there on");

    // set values are kept or refused, never shrunk; the refusal says which setting helps
    PoolAsk set = a;
    set.kv_gib = 16;
    p = plan_pool(unified128(60), set);
    expect(!p.ok && !p.kv_auto && has(p.error, "kvGib"), "kv_gib 16 with 60 GiB free: refused, with the setting to lower");
    set.kv_gib = 8;
    p = plan_pool(unified128(60), set);
    expect(p.ok && std::abs(p.kv_gib - 8) < 1e-9 && p.snapshots == kSnapAuto && fits_free(p, 60), "kv_gib 8 with 60 GiB free: as set");
    PoolAsk host = a;
    host.pinned_host = 8 * kGiB;
    p = plan_pool(unified128(52), host);
    expect(!p.ok && has(p.error, "host tier") && has(p.error, "hostCacheGib"), "a host tier that does not fit: named, with its setting");

    // memory the server takes before the engine counts once, like memory in use
    PoolAsk before = a;
    before.device_before = 1.6 * kGiB;
    const PoolPlan q = plan_pool(unified128(61.6), before), r = plan_pool(unified128(60), a);
    expect(q.ok && r.ok && std::abs(q.kv_gib - r.kv_gib) < 1e-6 && q.snapshots == r.snapshots,
           "device_before counts like memory already in use");
    // a retry's caps
    PoolAsk cap = a;
    cap.kv_auto_max = 8, cap.snapshots_auto_max = 16;
    p = plan_pool(unified128(110), cap);
    expect(p.ok && std::abs(p.kv_gib - 8) < 1e-9 && p.snapshots == 16, "caps 8 GiB / 16 hold on unified memory");

    // a machine too small as a whole: said so, with the need
    SystemMemory small = unified128(44);
    small.share = small.ram_total = small.ram_installed = gib(46);
    small.share_used = small.ram_total - small.ram_free;
    p = plan_pool(small, a);
    std::printf("  46 GiB machine: %s\n", p.error.c_str());
    expect(!p.ok && has(p.error, "This machine has too little memory for the model") && has(p.error, "of 46 GiB"),
           "a 46 GiB unified machine: too little memory as a whole");
}

void test_memory_failure() {
    std::printf("which errors are out of memory\n");
    expect(memory_failure("kern::draft_screen_build(dmodel, draft_screen, ...): out of memory (2)"),
           "a CUDA out of memory");
    expect(memory_failure("relayout_experts(...): out of memory (2)"), "the relayout's out of memory");
    expect(memory_failure("placement check failed:\n  spilled 0.33 GiB"), "a spilled block");
    expect(!memory_failure("not enough free memory (RAM) for the model: ..."), "the plan's own refusal is final");
    expect(!memory_failure("not enough GPU memory: the model needs ..."), "the share refusal is final");
    expect(!memory_failure("tensor x not loaded"), "anything else");
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    test_this_machine();
    test_share32();
    test_share96();
    test_share80();
    test_retry_caps();
    test_device();
    test_unknowns();
    test_advice();
    test_unified();
    test_memory_failure();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("engine_memplan_tests: %lld checks, %lld failed (%.2f s)\n", g_checks, g_fails, s);
    return g_fails == 0 ? 0 : 1;
}
