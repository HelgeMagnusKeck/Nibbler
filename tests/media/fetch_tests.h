// fetch_tests.h - the parts of the program fetch_tests, and what they share.
#pragma once

#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "tests/media/support.h"

#include "server/media/fetch/address.h"
#include "server/media/fetch/fetcher.h"
#include "server/media/fetch/guard.h"

namespace nibbler::media::test {

// How the sentence of a refused address ends.
inline constexpr const char* kTail = "; --image-fetch-private allows it";

// The python that runs tls_server.py: the program's argument, else the one on PATH.
inline std::string g_python = kWindows ? "python" : "python3";

// Log lines, kept for the checks.
struct LogLines {
    std::mutex mu;
    std::vector<std::string> lines;
    std::function<void(std::string_view)> sink() {
        return [this](std::string_view s) {
            std::lock_guard lock(mu);
            lines.emplace_back(s);
        };
    }
    // One line holds both.
    bool has(std::string_view a, std::string_view b) {
        std::lock_guard lock(mu);
        for (const std::string& l : lines)
            if (l.find(a) != std::string::npos && l.find(b) != std::string::npos) return true;
        return false;
    }
};

// What a fetch gave: the body, or the error's sentence.
inline std::string got_text(const Result<FetchedBytes>& r) { return r ? text_of(**r) : r.error().message; }

void test_rules();       // rule_tests.cpp
void test_guarded();     // guard_tests.cpp
void test_downloads();   // fetch_tests.cpp

}  // namespace nibbler::media::test
