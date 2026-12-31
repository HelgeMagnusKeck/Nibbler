// text.h - reading short pieces of protocol text: URLs, header lines, host names. ASCII only and case-blind where the
// protocols are. For the files of server/media.
#pragma once

#include <cstddef>
#include <string_view>

namespace nibbler::media {

constexpr char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }

constexpr bool equal_ci(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (lower(a[i]) != lower(b[i])) return false;
    return true;
}

// `prefix` in lower case.
constexpr bool starts_with_ci(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && equal_ci(s.substr(0, prefix.size()), prefix);
}

constexpr bool blank(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

constexpr std::string_view trim(std::string_view s) {
    while (!s.empty() && blank(s.front())) s.remove_prefix(1);
    while (!s.empty() && blank(s.back())) s.remove_suffix(1);
    return s;
}

// The last line that says something, of what a program wrote to its standard error.
constexpr std::string_view last_line(std::string_view s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.remove_suffix(1);
    const size_t at = s.rfind('\n');
    return at == std::string_view::npos ? s : s.substr(at + 1);
}

}  // namespace nibbler::media
