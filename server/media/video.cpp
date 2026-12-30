// video.cpp - video.h. A frame goes to its receiver the moment ffmpeg has written it, and ffmpeg is stopped after the
// last one, so a long video is never in memory decoded and never decoded further than needed.
#include "server/media/video.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <utility>

#include "server/media/ffmpeg.h"
#include "server/media/program.h"

namespace nibbler::media {

namespace {

bool parse_number(std::string_view s, int64_t& v) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc() && r.ptr == s.data() + s.size();
}

// "30000/1001"; 0 for anything else, "0/0" among it.
double parse_ratio(std::string_view s) {
    const size_t slash = s.find('/');
    int64_t top = 0, bottom = 1;
    if (!parse_number(s.substr(0, slash), top)) return 0;
    if (slash != std::string_view::npos && !parse_number(s.substr(slash + 1), bottom)) return 0;
    return bottom != 0 ? static_cast<double>(top) / static_cast<double>(bottom) : 0;
}

// Calls `field` with each "key=value" of a line of ffprobe's compact form: "packet|pts=0|duration=512|flags=K__".
template <class F>
void each_field(std::string_view line, F&& field) {
    for (size_t at = line.find('|'); at != std::string_view::npos;) {
        const size_t next = line.find('|', at + 1);
        const std::string_view one =
            line.substr(at + 1, next == std::string_view::npos ? std::string_view::npos : next - at - 1);
        at = next;
        if (const size_t eq = one.find('='); eq != std::string_view::npos) field(one.substr(0, eq), one.substr(eq + 1));
    }
}

}  // namespace

Result<VideoInfo> probe_video(const std::string& path, const DecodeLimits& limits) {
    if (ffprobe_exe().empty()) return fail("ffprobe is not on PATH");
    std::vector<std::string> args = {
        "-hide_banner", "-v", "error", "-select_streams", "v:0", "-show_entries",
        std::format("stream={},time_base,avg_frame_rate:{}:packet=pts,duration,flags", FrameSize::kStream, FrameSize::kSideData),
        "-of", "compact"};
    add_input(args, path);
    std::string text;
    auto run = run_program(ffprobe_exe(), args, [&](std::span<const uint8_t> c) {
        text.append(reinterpret_cast<const char*>(c.data()), c.size());
        return text.size() < (size_t{256} << 20);
    }, limits.probe_ms);
    if (!run) return std::unexpected(std::move(run.error()));
    if (run->timed_out) return fail("ffprobe took more than {} ms", limits.probe_ms);

    VideoInfo info;
    int64_t begin = INT64_MAX, end = INT64_MIN;   // in units of time_base
    double time_base = 0, header_fps = 0;
    FrameSize size;
    each_line(text, [&](std::string_view line) {
        int64_t v = 0;
        if (line.starts_with("packet|")) {
            int64_t at = INT64_MIN, duration = 0;
            bool discarded = false;
            each_field(line, [&](std::string_view key, std::string_view value) {
                if (key == "pts" && parse_number(value, v)) at = v;
                else if (key == "duration" && parse_number(value, v)) duration = v;
                else if (key == "flags") discarded = value.find('D') != std::string_view::npos;
            });
            if (discarded) return;
            ++info.frames;
            if (at == INT64_MIN) return;
            begin = std::min(begin, at);
            end = std::max(end, at + duration);
        } else if (line.starts_with("stream|")) {
            each_field(line, [&](std::string_view key, std::string_view value) {
                if (key == "time_base") time_base = parse_ratio(value);
                else if (key == "avg_frame_rate") header_fps = parse_ratio(value);
                else size.field(key, value);
            });
        }
    });
    info.width = size.width();
    info.height = size.height();
    if (info.frames == 0 || info.width <= 0 || info.height <= 0) return fail("no video stream found{}", because(run->errors, path));
    if (time_base > 0 && end > begin) {
        // Two products and their difference, not one product of the difference: the last bit of the rate depends on it, and
        // with it which frames a kernel picks.
        info.fps = static_cast<double>(info.frames) /
                   (static_cast<double>(end) * time_base - static_cast<double>(begin) * time_base);
    } else {
        info.fps = header_fps > 0 ? header_fps : 24.0;
    }
    if (static_cast<int64_t>(info.width) * info.height > limits.max_pixels)
        return fail("video frames of {}x{} pixels: above the limit of {}", info.width, info.height, limits.max_pixels);
    return info;
}

std::string select_filter(std::span<const int64_t> numbers) {
    std::string filter = "select='";
    for (size_t i = 0; i < numbers.size();) {
        const int64_t first = numbers[i];
        int64_t last = first;
        while (++i < numbers.size() && numbers[i] <= last + 1) last = numbers[i];
        if (filter.back() != '\'') filter += '+';
        filter += first == last ? std::format("eq(n\\,{})", first) : std::format("between(n\\,{}\\,{})", first, last);
    }
    return filter + "'";
}

Result<> read_frames(const std::string& path, const VideoInfo& info, std::span<const int64_t> numbers,
                     const DecodeLimits& limits, const std::function<void(std::span<const uint8_t>)>& frame) {
    if (numbers.empty()) return {};
    if (numbers.front() < 0 || !std::is_sorted(numbers.begin(), numbers.end()))
        return fail(Fault::broken, "the frame numbers do not ascend from 0");
    if (ffmpeg_exe().empty()) return fail("ffmpeg is not on PATH");

    // Windows takes 32,767 characters of command line. A list that needs more lets everything between its ends through, and
    // the frames in between are passed over here.
    std::string filter = select_filter(numbers);
    const bool everything = filter.size() > 24'000;
    if (everything) filter = std::format("select='between(n\\,{}\\,{})'", numbers.front(), numbers.back());

    size_t given = 0;                    // of `numbers`
    int64_t number = numbers.front();    // of the frame that comes next when everything comes
    NetpbmReader reader(
        [&](int32_t w, int32_t h, int, std::span<const uint8_t> pixels) -> Result<> {
            if (given == numbers.size()) return {};   // ffmpeg is about to be stopped
            if (w != info.width || h != info.height)
                return fail("a frame has {}x{} pixels, the file's header promises {}x{}", w, h, info.width, info.height);
            if (!everything) number = numbers[given];
            for (; given < numbers.size() && numbers[given] == number; ++given) frame(pixels);
            ++number;
            return {};
        },
        limits.max_pixels);
    std::vector<std::string> args = {"-hide_banner", "-nostdin", "-v", "error", "-hwaccel", "none", "-max_pixels",
                                     std::to_string(limits.max_pixels)};
    add_input(args, path);
    args.insert(args.end(), {"-map", "0:v:0", "-vf", filter, "-fps_mode", "passthrough", "-f", "image2pipe", "-c:v", "ppm",
                             "-pix_fmt", "rgb24", "pipe:1"});
    auto run = run_program(ffmpeg_exe(), args, [&](std::span<const uint8_t> chunk) {
        return reader.feed(chunk) && given < numbers.size();
    }, limits.video_ms);
    if (!run) return std::unexpected(std::move(run.error()));
    if (!reader.error().empty()) return fail("{}", reader.error());
    if (given == numbers.size()) return {};
    if (run->timed_out) return fail("ffmpeg took more than {} ms on the video", limits.video_ms);
    if (reader.last().empty()) return fail("ffmpeg delivered no frame{}", because(run->errors, path));
    for (; given < numbers.size(); ++given) frame(reader.last());
    return {};
}

}  // namespace nibbler::media
