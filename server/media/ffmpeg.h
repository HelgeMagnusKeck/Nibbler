// ffmpeg.h - what pictures and videos share in talking to ffmpeg and ffprobe: where the programs are, how a file is
// named to them, and the reader of the frames ffmpeg writes to its standard output.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/result.h"

namespace nibbler::media {

// The full paths of the two programs, looked up on PATH once; empty: not there. Any thread.
const std::string& ffmpeg_exe();
const std::string& ffprobe_exe();
bool ffmpeg_available();   // both of them

// Adds the arguments that name an input: always a local file and no other protocol, so that a playlist sent as a video
// cannot make ffmpeg open a URL.
void add_input(std::vector<std::string>& args, const std::string& path);

// Calls `line` with each line of ffprobe's output, without its end.
void each_line(std::string_view text, const std::function<void(std::string_view line)>& line);

// The size of the frames ffmpeg gives for a stream, from ffprobe's fields: the coded size, less what the file says is to be
// cut off, turned by the rotation of the file's display matrix.
class FrameSize {
public:
    // What to ask ffprobe for, in the form of -show_entries.
    static constexpr const char* kStream = "width,height";
    static constexpr const char* kSideData = "stream_side_data=rotation,crop_top,crop_bottom,crop_left,crop_right";

    void field(std::string_view key, std::string_view value) noexcept;   // one of ffprobe's; others are passed over
    int32_t width() const noexcept { return static_cast<int32_t>(sideways() ? high_ : wide_); }
    int32_t height() const noexcept { return static_cast<int32_t>(sideways() ? wide_ : high_); }

private:
    bool sideways() const noexcept;
    int64_t wide_ = 0, high_ = 0;
    double rotation_ = 0;   // degrees
};

// ": <what the program said last>", or nothing: the end of an error sentence. Without the name of the input file `path`
// and without addresses in memory: the sentence may reach a client or, as a note, the prompt, and has to be the same the
// next time.
std::string because(std::string_view errors, std::string_view path);

// Reads frames out of a byte stream as it arrives: ffmpeg's ppm ("P6", R G B) and pam ("P7", R G B A), one after the
// other. One thread.
class NetpbmReader {
public:
    // Called with each whole frame; the pixels are valid until the next frame is whole. An error stops the reader.
    using FrameSink = std::function<Result<>(int32_t width, int32_t height, int channels, std::span<const uint8_t> pixels)>;
    NetpbmReader(FrameSink sink, int64_t max_pixels) : sink_(std::move(sink)), max_pixels_(max_pixels) {}

    // False once something is wrong; error() then says what, and the program should be stopped.
    bool feed(std::span<const uint8_t> bytes);
    const std::string& error() const noexcept { return error_; }
    // The last whole frame's pixels; empty before the first.
    std::span<const uint8_t> last() const noexcept { return last_; }

private:
    bool parse_header();

    FrameSink sink_;
    int64_t max_pixels_;
    std::string header_;
    std::vector<uint8_t> pixels_, last_;   // the frame in progress and the one before
    size_t need_ = 0;                      // bytes of the frame in progress; 0: reading a header
    size_t filled_ = 0;
    int32_t width_ = 0, height_ = 0;
    int channels_ = 0;
    std::string error_;
};

}  // namespace nibbler::media
