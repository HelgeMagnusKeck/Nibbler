// watch_tests.cpp - runs the tests of server/watch, server/dashboard and server/api/tool_order.h.
#include "tests/watch/check.h"

int main() {
    using namespace nibbler::watch::test;
    const auto run = [](const char* name, void (*test)()) {
        const long long checks = g_checks, failed = g_failed;
        test();
        std::printf("%s: %lld checks, %lld failed\n", name, g_checks - checks, g_failed - failed);
    };
    run("monitor, totals, experts, tool order", monitor_tests);
    run("agents", agents_tests);
    run("page", page_tests);
    std::printf("%lld checks, %lld failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
