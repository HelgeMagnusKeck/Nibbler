// builder.cpp - numbers, strings and parsed values into a string (builder.h).
#include "sdk/json/builder.h"

#include <cmath>

namespace nibbler::json {

void append_escaped(std::string& out, std::string_view text) {
    const size_t at = out.size();
    out.resize(at + escape_bound(text.size()));
    const char* end = escape(out.data() + at, text);
    out.resize(static_cast<size_t>(end - out.data()));
}

Builder& Builder::integer(int64_t value) {
    char text[kNumberRoom];
    return raw({text, static_cast<size_t>(write_int(text, value) - text)});
}

Builder& Builder::unsigned_integer(uint64_t value) {
    char text[kNumberRoom];
    return raw({text, static_cast<size_t>(write_uint(text, value) - text)});
}

Builder& Builder::number(double value) {
    if (!std::isfinite(value)) return null();
    char text[kNumberRoom];
    return raw({text, static_cast<size_t>(write_double(text, value) - text)});
}

Builder& Builder::value(const Value& v) {
    std::string text;
    if (dump(v, text, {.ensure_ascii = false, .item_separator = ",", .key_separator = ":"}) != Errc::ok) return null();
    return raw(text);
}

}  // namespace nibbler::json
