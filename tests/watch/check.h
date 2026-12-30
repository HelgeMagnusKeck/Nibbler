// check.h - counts the checks of watch_tests and prints the ones that fail.
#pragma once

#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/json/json.h"

namespace nibbler::watch::test {

inline long long g_checks = 0, g_failed = 0;

template <class... A>
bool expect(bool ok, const char* format, const A&... values) {
    ++g_checks;
    if (ok) return true;
    ++g_failed;
    std::printf("FAILED ");
    if constexpr (sizeof...(A) == 0) std::fputs(format, stdout);
    else std::printf(format, values...);
    std::printf("\n");
    return false;
}

inline std::string join(const std::vector<std::string>& texts) {
    std::string s;
    for (const std::string& t : texts) s += (s.empty() ? "" : ",") + t;
    return s;
}

// The names of an object's members, in order.
inline std::string keys(const json::Value& object) {
    std::vector<std::string> names;
    for (const json::Member& m : object.members()) names.emplace_back(m.key);
    return join(names);
}

void agents_tests();
void monitor_tests();   // also the totals, the experts view and the order of tools
void page_tests();

}  // namespace nibbler::watch::test
