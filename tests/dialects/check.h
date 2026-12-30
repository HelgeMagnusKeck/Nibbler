// check.h - what the tests of the dialects and of the request's fields stand on: counted checks, a JSON text with its
// tree, and a table's line in a failure.
#pragma once

#include <cstdio>
#include <string>
#include <string_view>

#include "sdk/json/builder.h"
#include "sdk/json/json.h"

namespace nibbler::test {

inline int g_checks = 0, g_failed = 0;

inline bool check(bool ok, std::string_view what) {
    ++g_checks;
    if (ok) return true;
    ++g_failed;
    std::printf("FAILED %.*s\n", static_cast<int>(what.size()), what.data());
    return false;
}

inline bool expect(std::string_view got, std::string_view want, std::string_view what) {
    if (check(got == want, what)) return true;
    size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    std::printf("    they differ at byte %zu\n    got:      %.*s\n    expected: %.*s\n", at, static_cast<int>(got.size()),
                got.data(), static_cast<int>(want.size()), want.data());
    return false;
}

// A JSON text and its tree, which points into it.
struct Json {
    std::string text;
    json::Document doc;
    explicit Json(std::string_view t) : text(t) { check(doc.parse(text), "the test's own JSON: " + text); }
    Json(const Json&) = delete;
    Json& operator=(const Json&) = delete;
    const json::Value& root() const { return doc.root(); }
    const json::Value& operator[](std::string_view key) const { return doc.root()[key]; }
};

inline std::string compact(const json::Value& v) {
    std::string s;
    json::Builder(s).value(v);
    return s;
}

// The last line of a test program, and its exit code.
inline int report() {
    std::printf("%d checks, %d FAILED\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}

}  // namespace nibbler::test
