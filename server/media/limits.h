// limits.h - how much work and memory a picture or a video of a request may cost the server.
#pragma once

#include <cstdint>

namespace nibbler::media {

// For http(s) URLs.
struct FetchLimits {
    uint64_t max_bytes = 20ull << 20;    // a larger body fails and is not read further
    uint32_t phase_ms = 10'000;          // name lookup, connect, send, and each wait for more of the answer
    uint32_t total_ms = 20'000;          // the whole download with its redirects
    uint32_t max_redirects = 5;          // never from https to http
    uint64_t cache_bytes = 64ull << 20;  // bodies kept by their URL; the least recently used goes first
    // A failed URL's error is given again for this long without a new try: a client sends its whole history in every
    // request, and a dead link in it would otherwise cost its wait each time.
    uint32_t failure_ms = 60'000;
    uint32_t failures_kept = 256;
};

// For the files themselves. A size is known from the header, before anything is decoded.
struct DecodeLimits {
    int64_t max_pixels = 100'000'000;    // of a picture, or of one frame of a video
    int32_t max_side = 32'768;           // of a picture
    bool ffmpeg = true;                  // false: only the pictures the server reads by itself
    uint32_t picture_ms = 20'000;        // ffmpeg or ffprobe on a picture
    uint32_t probe_ms = 60'000;          // ffprobe on a video
    uint32_t video_ms = 300'000;         // ffmpeg on a video, with the time its receiver takes for the frames
};

}  // namespace nibbler::media
