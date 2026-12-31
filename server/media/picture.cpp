// picture.cpp - picture.h: the EXIF reader, the two decoders and the pixel work after them.
#include "server/media/picture.h"

#include <cstring>
#include <string>
#include <utility>

#include "server/media/ffmpeg.h"
#include "server/media/program.h"
#include "server/media/stb.h"

namespace nibbler::media {

namespace {

struct TiffReader {
    std::span<const uint8_t> d;
    bool little = false;
    bool has(size_t at, size_t n) const { return at <= d.size() && n <= d.size() - at; }
    uint32_t byte(size_t at) const { return d[at]; }
    uint32_t u16(size_t at) const { return little ? byte(at) | byte(at + 1) << 8 : byte(at) << 8 | byte(at + 1); }
    uint32_t u32(size_t at) const { return little ? u16(at) | u16(at + 2) << 16 : u16(at) << 16 | u16(at + 2); }
};

// Tag 0x0112 of the first directory of a TIFF block, which is what EXIF data is.
int tiff_orientation(std::span<const uint8_t> tiff) {
    if (tiff.size() >= 6 && std::memcmp(tiff.data(), "Exif\0\0", 6) == 0) tiff = tiff.subspan(6);
    TiffReader r{tiff};
    if (!r.has(0, 8)) return 1;
    if (tiff[0] == 'I' && tiff[1] == 'I') r.little = true;
    else if (!(tiff[0] == 'M' && tiff[1] == 'M')) return 1;
    if (r.u16(2) != 42) return 1;
    const size_t directory = r.u32(4);
    if (!r.has(directory, 2)) return 1;
    const uint32_t entries = r.u16(directory);
    for (uint32_t k = 0; k < entries; ++k) {
        const size_t e = directory + 2 + static_cast<size_t>(k) * 12;
        if (!r.has(e, 12)) return 1;
        if (r.u16(e) != 0x0112) continue;
        const uint32_t type = r.u16(e + 2);
        const uint32_t v = type == 3 ? r.u16(e + 8) : type == 4 ? r.u32(e + 8) : 1;
        return v >= 1 && v <= 8 ? static_cast<int>(v) : 1;
    }
    return 1;
}

Result<> check_size(int64_t w, int64_t h, const DecodeLimits& limits) {
    if (w <= 0 || h <= 0) return fail("picture of {}x{} pixels", w, h);
    if (w > limits.max_side || h > limits.max_side)
        return fail("picture of {}x{} pixels: a side above the limit of {}", w, h, limits.max_side);
    if (w * h > limits.max_pixels)
        return fail("picture of {}x{} pixels: above the limit of {} pixels", w, h, limits.max_pixels);
    return {};
}

Result<Image> decode_with_ffmpeg(std::span<const uint8_t> bytes, const DecodeLimits& limits) {
    if (ffmpeg_exe().empty()) return fail("not a JPEG, PNG, BMP or GIF, and ffmpeg is not on PATH");
    TempFile file;
    NIBBLER_TRY(file.write(bytes));
    Image image;
    Result<> size;
    NetpbmReader reader(
        [&](int32_t w, int32_t h, int channels, std::span<const uint8_t> pixels) -> Result<> {
            if (!image.rgb.empty()) return {};   // the first frame only
            if (size = check_size(w, h, limits); !size) return size;
            image.width = w;
            image.height = h;
            image.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
            if (channels == 4) composite_on_white(pixels.data(), pixels.size() / 4, image.rgb.data());
            else std::memcpy(image.rgb.data(), pixels.data(), image.rgb.size());
            return {};
        },
        limits.max_pixels);
    std::vector<std::string> args = {"-hide_banner", "-nostdin", "-v", "error", "-hwaccel", "none", "-max_pixels",
                                     std::to_string(limits.max_pixels)};
    add_input(args, file.path());
    args.insert(args.end(), {"-map", "0:v:0", "-frames:v", "1", "-f", "image2pipe", "-c:v", "pam", "-pix_fmt", "rgba",
                             "pipe:1"});
    auto run = run_program(ffmpeg_exe(), args, [&](std::span<const uint8_t> chunk) { return reader.feed(chunk); },
                           limits.picture_ms);
    if (!run) return std::unexpected(std::move(run.error()));
    if (!size) return std::unexpected(std::move(size.error()));
    if (!reader.error().empty()) return fail("ffmpeg output: {}", reader.error());
    if (run->timed_out) return fail("ffmpeg took more than {} ms on the picture", limits.picture_ms);
    if (image.rgb.empty()) return fail("ffmpeg could not decode the picture{}", because(run->errors, file.path()));
    return image;
}

// The upright size of a picture stb_image does not know.
Result<ImageSize> probe_with_ffprobe(std::span<const uint8_t> bytes, const DecodeLimits& limits) {
    if (ffprobe_exe().empty()) return fail("not a JPEG, PNG, BMP or GIF, and ffprobe is not on PATH");
    TempFile file;
    NIBBLER_TRY(file.write(bytes));
    // One frame is decoded too: the EXIF orientation of a WebP or a TIFF, which ffmpeg applies, is found with the frame, not
    // with the stream. ffprobe gives the frame's fields first, so the stream's size and what is cut off it count.
    std::vector<std::string> args = {
        "-hide_banner", "-v", "error", "-select_streams", "v:0", "-max_pixels", std::to_string(limits.max_pixels),
        "-read_intervals", "%+#1", "-show_entries",
        std::format("frame=width:frame_side_data=rotation:stream={}:{}", FrameSize::kStream, FrameSize::kSideData), "-of",
        "default=noprint_wrappers=1"};
    add_input(args, file.path());
    std::string text;
    auto run = run_program(ffprobe_exe(), args, [&](std::span<const uint8_t> c) {
        text.append(reinterpret_cast<const char*>(c.data()), c.size());
        return text.size() < (size_t{1} << 20);
    }, limits.picture_ms);
    if (!run) return std::unexpected(std::move(run.error()));
    FrameSize frame;
    each_line(text, [&](std::string_view line) {
        if (const size_t eq = line.find('='); eq != std::string_view::npos) frame.field(line.substr(0, eq), line.substr(eq + 1));
    });
    const ImageSize size{frame.width(), frame.height()};
    if (size.width <= 0 || size.height <= 0) return fail("ffprobe found no picture{}", because(run->errors, file.path()));
    NIBBLER_TRY(check_size(size.width, size.height, limits));
    return size;
}

const stbi_uc* stb_data(std::span<const uint8_t> bytes) { return reinterpret_cast<const stbi_uc*>(bytes.data()); }

}  // namespace

Result<ImageSize> probe_image(std::span<const uint8_t> bytes, const DecodeLimits& limits) {
    if (bytes.empty()) return fail("empty picture");
    int w = 0, h = 0, channels = 0;
    if (bytes.size() <= static_cast<size_t>(INT32_MAX) &&
        stbi_info_from_memory(stb_data(bytes), static_cast<int>(bytes.size()), &w, &h, &channels)) {
        NIBBLER_TRY(check_size(w, h, limits));
        if (exif_orientation(bytes) >= 5) std::swap(w, h);
        return ImageSize{w, h};
    }
    if (!limits.ffmpeg) return fail("not a JPEG, PNG, BMP or GIF picture");
    return probe_with_ffprobe(bytes, limits);
}

Result<Image> decode_image(std::span<const uint8_t> bytes, const DecodeLimits& limits) {
    if (bytes.empty()) return fail("empty picture");
    if (bytes.size() > static_cast<size_t>(INT32_MAX)) return fail("picture of {} bytes is too large", bytes.size());
    const int size = static_cast<int>(bytes.size());
    int w = 0, h = 0, channels = 0;
    if (!stbi_info_from_memory(stb_data(bytes), size, &w, &h, &channels)) {
        if (!limits.ffmpeg) return fail("not a JPEG, PNG, BMP or GIF picture");
        return decode_with_ffmpeg(bytes, limits);
    }
    NIBBLER_TRY(check_size(w, h, limits));
    stbi_uc* rgba = stbi_load_from_memory(stb_data(bytes), size, &w, &h, &channels, 4);
    if (!rgba) {
        // A variant stb_image does not read (an arithmetic-coded JPEG, say): ffmpeg may.
        const char* why = stbi_failure_reason();
        if (limits.ffmpeg && !ffmpeg_exe().empty())
            if (auto image = decode_with_ffmpeg(bytes, limits)) return image;
        return fail("{}", why ? why : "unknown error");
    }
    Image image{w, h, {}};
    image.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    composite_on_white(rgba, image.rgb.size() / 3, image.rgb.data());
    stbi_image_free(rgba);
    return apply_orientation(std::move(image), exif_orientation(bytes));
}

int exif_orientation(std::span<const uint8_t> b) {
    if (b.size() >= 4 && b[0] == 0xFF && b[1] == 0xD8) {   // JPEG: the first APP1 segment that is EXIF
        size_t pos = 2;
        while (pos + 4 <= b.size()) {
            if (b[pos] != 0xFF) return 1;
            const uint8_t marker = b[pos + 1];
            if (marker == 0xFF) {   // a fill byte
                ++pos;
                continue;
            }
            if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {   // markers without a length
                pos += 2;
                continue;
            }
            if (marker == 0xDA || marker == 0xD9) return 1;   // the picture itself: no EXIF comes before it
            const size_t len = static_cast<size_t>(b[pos + 2]) << 8 | b[pos + 3];
            if (len < 2 || pos + 2 + len > b.size()) return 1;
            if (marker == 0xE1 && len >= 8 && std::memcmp(&b[pos + 4], "Exif\0\0", 6) == 0)
                return tiff_orientation(b.subspan(pos + 4, len - 2));
            pos += 2 + len;
        }
        return 1;
    }
    static constexpr uint8_t kPng[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (b.size() >= 8 && std::memcmp(b.data(), kPng, 8) == 0) {   // PNG: an eXIf chunk
        const TiffReader r{b};
        size_t pos = 8;
        while (pos + 12 <= b.size()) {
            const size_t len = r.u32(pos);
            if (len > b.size() - pos - 12) return 1;
            if (std::memcmp(&b[pos + 4], "eXIf", 4) == 0) return tiff_orientation(b.subspan(pos + 8, len));
            if (std::memcmp(&b[pos + 4], "IEND", 4) == 0) return 1;
            pos += 12 + len;
        }
    }
    return 1;
}

Image apply_orientation(Image in, int o) {
    if (o <= 1 || o > 8) return in;
    const int32_t w = in.width, h = in.height;
    const bool turned = o >= 5;
    Image out{turned ? h : w, turned ? w : h, {}};
    out.rgb.resize(in.rgb.size());
    uint8_t* to = out.rgb.data();
    for (int32_t y = 0; y < out.height; ++y) {
        for (int32_t x = 0; x < out.width; ++x, to += 3) {
            int32_t sx = x, sy = y;   // the source pixel of (x, y)
            switch (o) {
                case 2: sx = w - 1 - x; break;                    // mirrored
                case 3: sx = w - 1 - x; sy = h - 1 - y; break;    // turned by 180 degrees
                case 4: sy = h - 1 - y; break;                    // upside down in a mirror
                case 5: sx = y; sy = x; break;                    // along the diagonal
                case 6: sx = y; sy = h - 1 - x; break;            // needs a quarter turn clockwise
                case 7: sx = w - 1 - y; sy = h - 1 - x; break;    // along the other diagonal
                case 8: sx = w - 1 - y; sy = x; break;            // needs a quarter turn the other way
                default: break;
            }
            std::memcpy(to, &in.rgb[(static_cast<size_t>(sy) * static_cast<size_t>(w) + static_cast<size_t>(sx)) * 3], 3);
        }
    }
    return out;
}

void composite_on_white(const uint8_t* rgba, size_t pixels, uint8_t* rgb) {
    for (size_t i = 0; i < pixels; ++i, rgba += 4, rgb += 3) {
        const uint32_t a = rgba[3];
        for (int c = 0; c < 3; ++c) {
            const uint32_t t = rgba[c] * a + 255 * (255 - a) + 128;
            rgb[c] = static_cast<uint8_t>(((t >> 8) + t) >> 8);   // t / 255, rounded; the colour itself for a = 255
        }
    }
}

}  // namespace nibbler::media
