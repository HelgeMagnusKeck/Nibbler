// base.h - small things every part of the server needs: clocks, random ids, and cutting text to a length.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/json/json.h"

namespace nibbler {

// Seconds since 1970, with fractions.
double unix_now() noexcept;
// Milliseconds of a clock that never jumps; only differences mean something.
double mono_ms() noexcept;

// The system memory this process has in use, in bytes; 0: not known. Files it only reads are not in it on Linux.
uint64_t process_ram() noexcept;

// From the system's generator for secrets.
uint64_t random_u64() noexcept;
// That many lower-case hexadecimal digits.
std::string random_hex(int digits);

// `x` with this many decimals (0 to 8).
double round_to(double x, int decimals) noexcept;

// Cuts UTF-8 text to at most this many characters. True if something was cut.
bool cut_chars(std::string& text, size_t max_chars);

// What a JSON tree made by hand points to (a json::Value owns nothing). It must live as long as the tree is used.
struct JsonStore {
    std::vector<std::unique_ptr<json::Value[]>> arrays;
    std::vector<std::unique_ptr<json::Member[]>> objects;
    std::vector<std::unique_ptr<std::string>> strings;
};

}  // namespace nibbler
