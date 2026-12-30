// video.h - a video file through ffprobe and ffmpeg: how many frames it has and how fast they come, and any of its
// frames as pixels. Both programs must be on PATH (ffmpeg.h).
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "sdk/api/result.h"
#include "server/media/limits.h"

namespace nibbler::media {

struct VideoInfo {
    int32_t width = 0, height = 0;   // of a decoded frame, upright
    int64_t frames = 0;              // counted, not what the header says: the packets of the first video stream, without
                                     // those an edit list discards, for the decoder never delivers them
    double fps = 0;                  // frames / (end - begin) of the packets' times; without times the header's average
};

// Reads the whole list of packets. `path` is a local file. Any thread.
Result<VideoInfo> probe_video(const std::string& path, const DecodeLimits& limits = {});

// Decodes the file once and calls `frame` with each frame asked for, in turn, on the caller's thread, as it arrives: R G B,
// width * height * 3 bytes, valid during the call. `numbers` ascend, counted from 0 in the order of display; a number that
// comes twice is given twice. A number the decoder does not deliver (a broken tail, a count that disagrees) gets the last
// frame that came. Fails when none comes, or when a frame is not of the size `info` promises. Any thread.
Result<> read_frames(const std::string& path, const VideoInfo& info, std::span<const int64_t> numbers,
                     const DecodeLimits& limits, const std::function<void(std::span<const uint8_t>)>& frame);

// ffmpeg's filter that lets these frames through and no others: "select='eq(n\,3)+between(n\,7\,9)'".
std::string select_filter(std::span<const int64_t> numbers);

}  // namespace nibbler::media
