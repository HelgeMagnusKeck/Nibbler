// content_hash.h - the 64 bits by which a file is known (Media::content). Whoever looks something up by them has no
// bytes to compare, so equal hashes must mean equal files: a change anywhere has to reach all bits at once. The
// tokenizer's hash (sdk/text/hash.h) is no substitute: its tables compare the text they find, and it lets a change of
// one word's top bit be undone by the next word. Not cryptographic.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace nibbler::media {

inline uint64_t content_hash(std::span<const uint8_t> bytes) noexcept {
    constexpr uint64_t k1 = 0x9E3779B97F4A7C15ull, k2 = 0xC2B2AE3D27D4EB4Full, k3 = 0x165667B19E3779F9ull,
                       k4 = 0x85EBCA77C2B2AE63ull;
    const auto word = [](const uint8_t* q) {
        uint64_t v;
        std::memcpy(&v, q, 8);
        return v;
    };
    const auto mix = [](uint64_t h, uint64_t w) { return std::rotl(h ^ (w * k2), 31) * k1; };
    const uint8_t* p = bytes.data();
    size_t n = bytes.size();
    uint64_t a = n * k1, b = k2, c = k3, d = k4;
    for (; n >= 32; p += 32, n -= 32) {   // four chains side by side keep the multipliers busy
        a = mix(a, word(p));
        b = mix(b, word(p + 8));
        c = mix(c, word(p + 16));
        d = mix(d, word(p + 24));
    }
    uint64_t h = std::rotl(a, 1) + std::rotl(b, 7) + std::rotl(c, 12) + std::rotl(d, 18);
    for (; n >= 8; p += 8, n -= 8) h = std::rotl(mix(h, word(p)), 27) * k1 + k4;
    if (n != 0) {
        uint64_t w = 0;
        std::memcpy(&w, p, n);
        h = mix(h ^ n, w);
    }
    h = (h ^ h >> 33) * 0xFF51AFD7ED558CCDull;
    h = (h ^ h >> 33) * 0xC4CEB9FE1A85EC53ull;
    return h ^ h >> 33;
}

}  // namespace nibbler::media
