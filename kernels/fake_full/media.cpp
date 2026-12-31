// media.cpp - pictures and videos (media.h).
#include "media.h"

#include <algorithm>

namespace fake_full {

using namespace nibbler;

std::vector<int64_t> frames_of(const Media& m) {
    if (m.kind == MediaKind::picture) return {0};
    std::vector<int64_t> frames;
    const double step = std::max(1.0, m.fps);
    for (int k = 0; k < 8; ++k)
        if (const auto n = static_cast<int64_t>(k * step); n < m.frames) frames.push_back(n);
    return frames;
}

size_t tokens_of(const Media& m) {
    const auto cells = [](int32_t pixels) { return (static_cast<size_t>(std::max(1, pixels)) + 31) / 32; };
    return frames_of(m).size() * std::min<size_t>(64, cells(m.width) * cells(m.height));
}

Result<std::vector<uint32_t>> look_at(const Media& m) {
    // The one picture there is never memory for, so that a server's way with Fault::busy can be tested.
    if (m.kind == MediaKind::picture && m.width == 13)
        return fail(Fault::busy, "the memory for pictures is full, try again later");
    std::vector<uint32_t> colours;
    const std::vector<int64_t> frames = frames_of(m);
    const auto pixels = static_cast<uint64_t>(m.width) * static_cast<uint64_t>(m.height);
    bool whole = pixels > 0;
    NIBBLER_TRY(m.read(frames, [&](std::span<const uint8_t> rgb) {
        if (rgb.size() != pixels * 3) whole = false;
        if (!whole) return;
        uint64_t sum[3] = {};
        for (size_t i = 0; i < rgb.size(); ++i) sum[i % 3] += rgb[i];
        uint32_t colour = 0;
        for (const uint64_t s : sum) colour = colour << 8 | static_cast<uint32_t>((s + pixels / 2) / pixels);
        colours.push_back(colour);
    }));
    if (!whole || colours.size() != frames.size()) return fail(Fault::broken, "a frame is missing or has the wrong size");
    return colours;
}

std::string describe(const std::vector<Seen>& seen) {
    if (seen.empty()) return "I see no pictures.";
    std::string s;
    for (size_t i = 0; i < seen.size(); ++i) {
        const Media& m = *seen[i].media;
        const std::string_view kind = m.kind == MediaKind::video ? "video" : "picture";
        s += std::format("{}{}: {} {}x{}", i ? "\n" : "", i + 1, kind, m.width, m.height);
        for (const uint32_t c : seen[i].colours) s += std::format(" #{:06x}", c);
    }
    return s;
}

}  // namespace fake_full
