// values.cpp - the small readings of JSON values in values.h.
#include "server/dialects/values.h"

namespace nibbler::dialects {

bool truthy(const json::Value& v) noexcept {
    switch (v.type()) {
        case json::Type::null: return false;
        case json::Type::boolean: return v.as_bool();
        case json::Type::number: return v.as_double() != 0.0 || !v.integer_text().empty();
        case json::Type::string: return !v.as_string().empty();
        default: return v.size() > 0;
    }
}

std::string_view head(std::string_view text, size_t max_bytes) noexcept {
    if (text.size() <= max_bytes) return text;
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(text[n]) & 0xC0) == 0x80) --n;
    return text.substr(0, n);
}

std::string brief(const json::Value& value, size_t max_bytes) {
    std::string s;
    json::dump(value, s, {.ensure_ascii = false});
    if (s.size() > max_bytes) s = std::string(head(s, max_bytes - 3)) + "...";
    return s;
}

}  // namespace nibbler::dialects
