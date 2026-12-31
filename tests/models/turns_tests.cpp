// turns_tests.cpp - the GPU's turns (server/models/turns.h): never two engines at once, the same time for busy ones,
// work nobody waits for behind all other, several threads of one engine, and what the gate costs an engine that is alone.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#include "server/models/turns.h"

using namespace nibbler;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

namespace {

int checks = 0, failures = 0;

void check(bool ok, const char* what, int line) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Counts whose engine is inside, and that never two are.
struct Gpu {
    std::atomic<int> inside[3] = {};
    std::atomic<bool> overlap = false;
    void unit(int engine, std::chrono::microseconds time) {
        ++inside[engine];
        for (int i = 0; i < 3; ++i) overlap = overlap || (i != engine && inside[i] > 0);
        std::this_thread::sleep_for(time);
        for (int i = 0; i < 3; ++i) overlap = overlap || (i != engine && inside[i] > 0);
        --inside[engine];
    }
};

// Three engines, each with two threads that take, pass and give in every order.
void never_two() {
    models::TurnGate gate;
    std::unique_ptr<Turns> lanes[3] = {gate.lane(), gate.lane(), gate.lane()};
    Gpu gpu;
    std::atomic<int> units = 0;
    std::vector<std::thread> threads;
    for (int i = 0; i < 6; ++i)
        threads.emplace_back([&, i] {
            const int e = i % 3;
            for (int n = 0; n < 20; ++n) {
                auto free = (n + i) % 5 ? std::nullopt : Turn::if_free(lanes[e].get());
                Turn t = free ? std::move(*free) : Turn(lanes[e].get());
                for (int k = 0; k < n % 4; ++k) gpu.unit(e, 50us), ++units, t.pass();
                gpu.unit(e, 20us), ++units;
            }
        });
    for (auto& t : threads) t.join();
    CHECK(!gpu.overlap && units == 6 * (20 + 5 * (0 + 1 + 2 + 3)));
}

// Long units of one engine and short ones of another get the same time. One that gives its turn back after every unit
// instead of passing gets one unit in turn, and the other still knows that it is wanted.
void the_same_time(bool gives) {
    models::TurnGate gate;
    const auto a = gate.lane(), b = gate.lane();
    std::atomic<bool> stop = false;
    double used[2] = {};
    int wanted = 0, units = 0;
    std::thread first([&] {
        Turn t(a.get());
        while (!stop) {
            wanted += a->wanted(), ++units;
            const auto from = Clock::now();
            std::this_thread::sleep_for(75ms);
            used[0] += ms_since(from);
            t.pass();
        }
    });
    std::thread second([&] {
        std::optional<Turn> t;
        while (!stop) {
            if (!t) t.emplace(b.get());
            const auto from = Clock::now();
            std::this_thread::sleep_for(10ms);
            used[1] += ms_since(from);
            if (gives) t.reset();
            else t->pass();
        }
    });
    std::this_thread::sleep_for(gives ? 500ms : 1500ms);
    stop = true;
    first.join(), second.join();
    std::printf("two busy engines: %.0f and %.0f ms\n", used[0], used[1]);
    CHECK(gives ? used[1] > 0 : used[0] < 2 * used[1] && used[1] < 2 * used[0]);   // unit by unit it would be five times
    CHECK(wanted >= units - 2);   // not while the other one starts or has ended
}

// An engine that comes later waits for one unit, however long the other one has been alone.
void one_unit() {
    models::TurnGate gate;
    const auto a = gate.lane(), b = gate.lane();
    std::atomic<bool> stop = false;
    std::atomic<int> units = 0;
    std::thread busy([&] {
        Turn t(a.get());
        while (!stop) std::this_thread::sleep_for(10ms), ++units, t.pass();
    });
    while (units < 20) std::this_thread::sleep_for(1ms);
    CHECK(!b->wanted());
    const int before = units;
    {
        Turn t(b.get());
        CHECK(units - before <= 1 && b->wanted());
    }
    stop = true;
    busy.join();
}

// Work nobody waits for gets the turn only when no other engine has it or wants it.
void if_free() {
    models::TurnGate gate;
    const auto a = gate.lane(), b = gate.lane();
    a->take();
    CHECK(!b->try_take() && !a->wanted() && a->try_take());   // a's own: it has the turn
    a->give(), a->give();
    CHECK(b->try_take());
    std::thread waits([&] { Turn t(a.get()); });
    while (b->try_take()) b->give(), std::this_thread::sleep_for(1ms);   // until a waits
    b->give();
    waits.join();
    CHECK(Turn::if_free(b.get()).has_value() && Turn::if_free(nullptr).has_value());
    CHECK(a->try_take());   // b's ended with its object
    a->give();
}

// A second thread of the engine that has the turn comes in at once, and both must leave before another engine comes.
void two_threads() {
    models::TurnGate gate;
    const auto a = gate.lane(), b = gate.lane();
    a->take();
    a->take();
    std::atomic<bool> in = false;
    std::thread other([&] {
        Turn t(b.get());
        in = true;
        std::this_thread::sleep_for(20ms);
    });
    while (!a->wanted()) std::this_thread::sleep_for(1ms);
    std::thread passes([&] { a->pass(), a->give(); });
    std::this_thread::sleep_for(20ms);
    CHECK(!in);
    a->give();
    passes.join();
    CHECK(in);
    other.join();
}

void alone() {
    models::TurnGate gate;
    const auto a = gate.lane();
    constexpr int kTimes = 1'000'000;
    a->take();
    auto from = Clock::now();
    for (int i = 0; i < kTimes; ++i) a->pass();
    const double pass = ms_since(from);
    a->give();
    from = Clock::now();
    for (int i = 0; i < kTimes; ++i) a->take(), a->give();
    std::printf("alone: %.1f ns for pass(), %.1f for take() and give()\n", pass, ms_since(from));
    CHECK(pass < 200);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    never_two(), the_same_time(false), the_same_time(true), one_unit(), if_free(), two_threads(), alone();
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
