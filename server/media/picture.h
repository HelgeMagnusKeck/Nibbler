// picture.h - a picture's bytes to upright, opaque pixels: JPEG, PNG, BMP and GIF (its first frame) by stb_image, every
// other format through ffmpeg when it is on PATH. Its size is read from the header and held to the limits before a
// pixel is decoded. Pure functions, any thread.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "sdk/api/result.h"
#include "server/media/limits.h"

namespace nibbler::media {

struct ImageSize {
    int32_t width = 0, height = 0;
};

struct Image {
    int32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;   // width * height * 3: R G B, row by row from the top
};

// The upright size, from the header (for a format stb_image does not read, an ffprobe run).
Result<ImageSize> probe_image(std::span<const uint8_t> bytes, const DecodeLimits& limits = {});
// The pixels, turned upright by the EXIF orientation, transparency laid on white.
Result<Image> decode_image(std::span<const uint8_t> bytes, const DecodeLimits& limits = {});

// The EXIF orientation (1 to 8; 1: upright, or none given) of a JPEG or a PNG.
int exif_orientation(std::span<const uint8_t> bytes);
// Turns and mirrors a picture so that orientation `o` is upright. An unknown one changes nothing.
Image apply_orientation(Image image, int o);
// R G B A to R G B on white: round((c * a + 255 * (255 - a)) / 255).
void composite_on_white(const uint8_t* rgba, size_t pixels, uint8_t* rgb);

}  // namespace nibbler::media
