// values.h - what the two sides of the border test send each other: every field has a value of its own, so a field
// that is lost, swapped or cut shows.
#pragma once

#include <vector>

#include "sdk/api/kernel.h"

namespace border_test {

using namespace nibbler;

inline const Sampling kSampling{0.5f, 0.25f, 0.125f, 7, 1.5f, -0.5f, 1.25f, 99, 0xFEDCBA9876543210ull};
inline bool same(const Sampling& a, const Sampling& b) {
    return a.temperature == b.temperature && a.top_p == b.top_p && a.min_p == b.min_p && a.top_k == b.top_k &&
           a.presence == b.presence && a.frequency == b.frequency && a.repetition == b.repetition &&
           a.last_n == b.last_n && a.seed == b.seed;
}

inline constexpr Memory kMemory{11, 12, 13, true, 14, 15};
inline bool same(const Memory& a, const Memory& b) {
    return a.most == b.most && a.gpu == b.gpu && a.ram == b.ram && a.one == b.one && a.mapped == b.mapped &&
           a.commit == b.commit;
}

inline constexpr HeldMemory kHeld{16, 17, 0}, kFreed{18, 19, 20};
inline bool same(const HeldMemory& a, const HeldMemory& b) { return a.gpu == b.gpu && a.mapped == b.mapped && a.ram == b.ram; }

inline bool same(std::span<const int32_t> a, std::initializer_list<int32_t> b) {
    return std::vector<int32_t>(a.begin(), a.end()) == std::vector<int32_t>(b);
}

// A video of the server's: three frames of 2 x 1 pixels, frame n filled with the byte n.
struct TestVideo final : Media {
    TestVideo() { kind = MediaKind::video, content = 0xABCDEF0123456789ull, width = 2, height = 1, frames = 3, fps = 1.5; }
    Result<> read(std::span<const int64_t> numbers,
                  const std::function<void(std::span<const uint8_t>)>& frame) const override {
        for (const int64_t n : numbers) {
            if (n >= frames) return fail(Fault::busy, "there is no frame {}", n);
            const std::vector<uint8_t> rgb(6, static_cast<uint8_t>(n));
            frame(rgb);
        }
        return {};
    }
};
struct TestPicture final : Media {
    TestPicture() { width = 640, height = 480; }
    Result<> read(std::span<const int64_t>, const std::function<void(std::span<const uint8_t>)>&) const override {
        return {};
    }
};

inline constexpr std::string_view kFolder = "a folder/\xC3\xBC";
inline constexpr std::string_view kStore = "a store";
inline constexpr uint64_t kPool = 0x123456789ABull;

}  // namespace border_test
