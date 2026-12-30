// inline.cpp - inline.h: a table lookup for each base64 character, the header of a data: URL, and the walk that shortens.
#include "server/media/inline.h"

#include <algorithm>
#include <array>
#include <format>

#include "server/media/text.h"
#include "server/media/tree.h"

namespace nibbler::media {

namespace {

constexpr uint8_t kSkip = 0xFE;   // white space
constexpr uint8_t kBad = 0xFF;

constexpr std::array<uint8_t, 256> kSextets = [] {
    std::array<uint8_t, 256> t{};
    t.fill(kBad);
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < alphabet.size(); ++i) t[static_cast<uint8_t>(alphabet[i])] = static_cast<uint8_t>(i);
    t['-'] = 62;   // the URL-safe alphabet
    t['_'] = 63;
    for (const char c : {' ', '\t', '\r', '\n', '\f', '\v'}) t[static_cast<uint8_t>(c)] = kSkip;
    return t;
}();

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    const char l = lower(c);
    return l >= 'a' && l <= 'f' ? l - 'a' + 10 : -1;
}

constexpr size_t kElideMin = 512;   // shorter texts stay
constexpr int kElideDepth = 64;     // no request keeps a picture deeper

bool long_data_url(std::string_view s) { return s.size() >= kElideMin && starts_with_ci(s, "data:"); }

bool is_base64_source(const json::Value& object) { return object["type"].as_string() == "base64"; }

bool needs_eliding(const json::Value& v, int depth) {
    if (depth > kElideDepth) return false;
    if (v.is_string()) return long_data_url(v.as_string());
    for (const json::Value& item : v.items())
        if (needs_eliding(item, depth + 1)) return true;
    const bool base64 = v.is_object() && is_base64_source(v);
    for (const json::Member& m : v.members()) {
        if (base64 && m.key == "data" && m.value.as_string().size() >= kElideMin) return true;
        if (needs_eliding(m.value, depth + 1)) return true;
    }
    return false;
}

json::Value elided(const json::Value& v, JsonStore& store, int depth, bool base64_data) {
    if (depth > kElideDepth) return v;
    if (v.is_string()) {
        const std::string_view s = v.as_string();
        if (base64_data && s.size() >= kElideMin)
            return json::Value::string(keep(store, std::format("({} characters of base64)", s.size())));
        if (!long_data_url(s)) return v;
        const size_t comma = s.find(',');
        const std::string_view head = s.substr(0, comma == std::string_view::npos ? 5 : std::min<size_t>(comma + 1, 120));
        return json::Value::string(keep(store, std::format("{}... ({} characters)", head, s.size())));
    }
    if (v.is_array()) {
        std::vector<json::Value> items(v.items().begin(), v.items().end());
        for (json::Value& item : items) item = elided(item, store, depth + 1, false);
        return array_of(store, items);
    }
    if (v.is_object()) {
        const bool base64 = is_base64_source(v);
        std::vector<json::Member> members(v.members().begin(), v.members().end());
        for (json::Member& m : members) m.value = elided(m.value, store, depth + 1, base64 && m.key == "data");
        return object_of(store, members);
    }
    return v;
}

}  // namespace

Result<std::vector<uint8_t>> decode_base64(std::string_view text) {
    std::vector<uint8_t> out;
    out.reserve(text.size() / 4 * 3 + 3);
    uint32_t group = 0;
    size_t have = 0, pad = 0;   // sextets in `group`; '=' seen
    for (size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<uint8_t>(text[i]);
        if (c == '=') {
            ++pad;
            continue;
        }
        const uint8_t v = kSextets[c];
        if (v == kSkip) continue;
        if (v == kBad) return fail("base64: character 0x{:02x} at offset {} is not base64", unsigned{c}, i);
        if (pad) return fail("base64: data after '=' padding at offset {}", i);
        group = group << 6 | v;
        if (++have < 4) continue;
        out.push_back(static_cast<uint8_t>(group >> 16));
        out.push_back(static_cast<uint8_t>(group >> 8));
        out.push_back(static_cast<uint8_t>(group));
        group = 0;
        have = 0;
    }
    // A last group of 2 or 3 characters carries 1 or 2 bytes; '=', when there is any, must fill it up to 4.
    if (have == 1) return fail("base64: the text ends with a lone character (truncated data)");
    if (pad && (pad > 2 || have + pad != 4)) return fail("base64: wrong '=' padding");
    if (have == 2) {
        out.push_back(static_cast<uint8_t>(group >> 4));
    } else if (have == 3) {
        out.push_back(static_cast<uint8_t>(group >> 10));
        out.push_back(static_cast<uint8_t>(group >> 2));
    }
    return out;
}

Result<DataUrl> parse_data_url(std::string_view url) {
    if (!starts_with_ci(url, "data:")) return fail("not a data: URL");
    url.remove_prefix(5);
    const size_t comma = url.find(',');
    if (comma == std::string_view::npos) return fail("data: URL without ','");
    std::string_view head = url.substr(0, comma);
    const std::string_view data = url.substr(comma + 1);

    DataUrl out;
    bool base64 = false;
    for (bool first = true;; first = false) {   // the type, then parameters
        const size_t end = head.find(';');
        const std::string_view field = trim(head.substr(0, end));
        if (first) {
            for (const char c : field) out.mime += lower(c);
        } else if (equal_ci(field, "base64")) {
            base64 = true;
        }
        if (end == std::string_view::npos) break;
        head.remove_prefix(end + 1);
    }
    if (base64) {
        auto bytes = decode_base64(data);
        if (!bytes) return fail_with("data: URL", bytes.error());
        out.bytes = std::move(*bytes);
        return out;
    }
    out.bytes.reserve(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        if (data[i] == '%' && i + 2 < data.size() && hex_value(data[i + 1]) >= 0 && hex_value(data[i + 2]) >= 0) {
            out.bytes.push_back(static_cast<uint8_t>(hex_value(data[i + 1]) * 16 + hex_value(data[i + 2])));
            i += 2;
        } else {
            out.bytes.push_back(static_cast<uint8_t>(data[i]));
        }
    }
    return out;
}

json::Value elide_media(const json::Value& value, JsonStore& store) {
    return needs_eliding(value, 0) ? elided(value, store, 0, false) : value;
}

}  // namespace nibbler::media
