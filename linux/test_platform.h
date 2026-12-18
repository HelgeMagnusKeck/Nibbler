// test_platform.h - Linux port: the tests' helpers that are Win32 on Windows (a thread pinned to a fast core, the
// machine's load from /proc/stat). Included by the tests' check.h files on Linux, inside their own namespaces.
#pragma once
#ifndef _WIN32
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <cstdio>
#include <fstream>
#include <string>

namespace fp4_linux_test {

// Pins the calling thread to the last core of the fastest kind (highest cpu_capacity) while it lives.
struct Pin {
    cpu_set_t old{};
    bool pinned = false;
    std::string what = "not pinned";
    Pin() {
        if (pthread_getaffinity_np(pthread_self(), sizeof old, &old) != 0) return;
        const int n = static_cast<int>(sysconf(_SC_NPROCESSORS_CONF));
        int best = -1, best_cap = -1, cores = 0;
        for (int c = 0; c < n; ++c) {
            if (!CPU_ISSET(c, &old)) continue;
            ++cores;
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity");
            int cap = 1024;
            if (f) f >> cap;
            if (cap >= best_cap) best_cap = cap, best = c;
        }
        if (best < 0) return;
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(best, &one);
        if (pthread_setaffinity_np(pthread_self(), sizeof one, &one) != 0) return;
        pinned = true;
        what = "pinned to core " + std::to_string(best) + " of " + std::to_string(cores) + " (cpu_capacity " +
               std::to_string(best_cap) + ", the fastest kind)";
    }
    ~Pin() {
        if (pinned) pthread_setaffinity_np(pthread_self(), sizeof old, &old);
    }
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;
};

// How busy all cores were between construction and busy() (0 to 1), from /proc/stat.
struct MachineLoad {
    unsigned long long idle0 = 0, total0 = 0;
    static void sample(unsigned long long& idle, unsigned long long& total) {
        idle = total = 0;
        std::FILE* f = std::fopen("/proc/stat", "r");
        if (!f) return;
        unsigned long long v[10] = {};
        if (std::fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4],
                        &v[5], &v[6], &v[7], &v[8], &v[9]) >= 4) {
            idle = v[3] + v[4];
            for (int i = 0; i < 8; ++i) total += v[i];
        }
        std::fclose(f);
    }
    MachineLoad() { sample(idle0, total0); }
    double busy() const {
        unsigned long long idle, total;
        sample(idle, total);
        const double t = static_cast<double>(total - total0);
        return t > 0 ? 1.0 - static_cast<double>(idle - idle0) / t : 0.0;
    }
};

}  // namespace fp4_linux_test
#endif
