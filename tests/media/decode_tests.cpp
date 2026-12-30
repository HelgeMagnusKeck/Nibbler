// decode_tests.cpp - pictures against the pixels Pillow gives for them (data/decoded.bin), and videos: how many frames, how
// fast, and each frame against ffmpeg's own full decode of the same file.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>

#include "server/media/ffmpeg.h"
#include "server/media/picture.h"
#include "server/media/program.h"
#include "server/media/video.h"
#include "tests/media/media_tests.h"
#include "tests/media/support.h"

namespace nibbler::media::test {

namespace {

// data/decoded.bin: "<name> <width> <height>\n" and the pixels, one picture after the other (make_goldens.py).
std::map<std::string, Image> load_goldens() {
    std::map<std::string, Image> out;
    const auto b = data_file("decoded.bin");
    for (size_t at = 0; at < b.size();) {
        const size_t end = static_cast<size_t>(std::find(b.begin() + static_cast<std::ptrdiff_t>(at), b.end(), '\n') - b.begin());
        const std::string line(b.begin() + static_cast<std::ptrdiff_t>(at), b.begin() + static_cast<std::ptrdiff_t>(end));
        char name[64] = {};
        Image image;
        if (std::sscanf(line.c_str(), "%63s %d %d", name, &image.width, &image.height) != 3) break;
        const size_t size = static_cast<size_t>(image.width) * static_cast<size_t>(image.height) * 3;
        if (end + 1 + size > b.size()) break;
        image.rgb.assign(b.begin() + static_cast<std::ptrdiff_t>(end + 1), b.begin() + static_cast<std::ptrdiff_t>(end + 1 + size));
        out[name] = std::move(image);
        at = end + 1 + size;
    }
    return out;
}

struct Difference {
    int most = 0;
    double mean = 0;
};
Difference difference(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    Difference d;
    if (a.size() != b.size()) return {256, 256};
    double sum = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const int v = std::abs(int{a[i]} - int{b[i]});
        d.most = std::max(d.most, v);
        sum += v;
    }
    d.mean = sum / static_cast<double>(a.size());
    return d;
}

bool run_ffmpeg(std::vector<std::string> args, const OutputSink& sink = [](std::span<const uint8_t>) { return true; }) {
    args.insert(args.begin(), {"-hide_banner", "-nostdin", "-v", "error", "-y"});
    const auto r = run_program(ffmpeg_exe(), args, sink, 30'000);
    return expect(r && r->exit_code == 0, "ffmpeg makes a test file: %s", r ? r->errors.c_str() : r.error().message.c_str());
}

using Frames = std::vector<std::vector<uint8_t>>;

// Every frame of a video in one go, straight from ffmpeg.
Frames all_frames(const std::string& path, size_t frame_bytes) {
    std::vector<uint8_t> raw;
    run_ffmpeg({"-hwaccel", "none", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "pipe:1"},
               [&](std::span<const uint8_t> c) {
                   raw.insert(raw.end(), c.begin(), c.end());
                   return true;
               });
    Frames out;
    for (size_t at = 0; at + frame_bytes <= raw.size(); at += frame_bytes)
        out.emplace_back(raw.begin() + static_cast<std::ptrdiff_t>(at), raw.begin() + static_cast<std::ptrdiff_t>(at + frame_bytes));
    return out;
}

Result<Frames> some_frames(const std::string& path, const VideoInfo& info, const std::vector<int64_t>& numbers,
                           const DecodeLimits& limits = {}) {
    Frames out;
    auto r = read_frames(path, info, numbers, limits, [&](std::span<const uint8_t> px) { out.emplace_back(px.begin(), px.end()); });
    if (!r) return std::unexpected(std::move(r.error()));
    return out;
}

// `got` is what `all` has at `numbers`; a number past the end stands for the last frame asked for that is there.
bool frames_match(const Result<Frames>& got, const Frames& all, const std::vector<int64_t>& numbers) {
    if (!got || got->size() != numbers.size() || all.empty()) return false;
    const std::vector<uint8_t>* last = nullptr;
    for (size_t i = 0; i < numbers.size(); ++i) {
        const auto n = static_cast<size_t>(numbers[i]);
        if (n < all.size()) last = &all[n];
        if (!last || (*got)[i] != *last) return false;
    }
    return true;
}

// An mp4 with a clap box in its first sample entry: only the middle width x height pixels are to be shown.
std::vector<uint8_t> cropped(std::vector<uint8_t> file, uint32_t width, uint32_t height) {
    const auto find = [&](std::string_view name, size_t from) {
        return static_cast<size_t>(std::search(file.begin() + static_cast<ptrdiff_t>(from), file.end(), name.begin(), name.end()) - file.begin());
    };
    const auto get = [&](size_t at) { return uint32_t{file[at]} << 24 | uint32_t{file[at + 1]} << 16 | uint32_t{file[at + 2]} << 8 | file[at + 3]; };
    const auto put = [](std::vector<uint8_t>& b, size_t at, uint32_t v) {
        for (size_t i = 0; i < 4; ++i) b[at + i] = static_cast<uint8_t>(v >> (24 - 8 * i));
    };
    std::vector<uint8_t> box(40);
    const uint32_t words[] = {40, 0x636C6170, width, 1, height, 1, 0, 1, 0, 1};   // "clap"; then fractions: size and offset
    for (size_t i = 0; i < 10; ++i) put(box, i * 4, words[i]);
    size_t at = 0;
    std::vector<size_t> sizes;   // of the boxes that hold it, the sample entry last
    for (const char* name : {"moov", "trak", "mdia", "minf", "stbl", "stsd"}) sizes.push_back((at = find(name, at)) - 4);
    sizes.push_back(at + 12);   // stsd: name, version and flags, count, then the entry
    const size_t end = sizes.back() + get(sizes.back());
    for (const size_t s : sizes) put(file, s, get(s) + 40);
    file.insert(file.begin() + static_cast<ptrdiff_t>(end), box.begin(), box.end());
    return file;
}

// A WebP file with nothing but its pixels, given an EXIF orientation: RIFF with the chunks VP8X, the pixels', EXIF.
std::vector<uint8_t> webp_with_orientation(const std::vector<uint8_t>& webp, uint8_t orientation) {
    const uint8_t extended[] = {'V', 'P', '8', 'X', 10, 0, 0, 0, 0x08, 0, 0, 0, 72 - 1, 0, 0, 56 - 1, 0, 0};   // 72 x 56
    const uint8_t exif[] = {'E', 'X', 'I', 'F', 26, 0, 0, 0, 'I', 'I', 42, 0, 8, 0, 0, 0,
                            1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, orientation, 0, 0, 0, 0, 0, 0, 0};
    std::vector<uint8_t> out(webp.begin(), webp.begin() + 12);
    out.insert(out.end(), std::begin(extended), std::end(extended));
    out.insert(out.end(), webp.begin() + 12, webp.end());
    out.insert(out.end(), std::begin(exif), std::end(exif));
    const size_t size = out.size() - 8;
    for (size_t i = 0; i < 4; ++i) out[4 + i] = static_cast<uint8_t>(size >> (8 * i));
    return out;
}

}  // namespace

void test_pictures() {
    Section s{"pictures", ""};
    const auto goldens = load_goldens();
    expect(goldens.size() == 14, "14 pictures in decoded.bin (%zu)", goldens.size());
    int jpeg_most = 0;
    for (const auto& [name, want] : goldens) {
        const auto bytes = data_file(name);
        const bool needs_ffmpeg = name.ends_with(".webp") || name.ends_with(".tiff");
        if (needs_ffmpeg && !ffmpeg_available()) continue;
        const auto got = decode_image(bytes);
        const auto size = probe_image(bytes);
        if (!expect(got.has_value(), "%s decodes: %s", name.c_str(), got ? "" : got.error().message.c_str())) continue;
        expect(got->width == want.width && got->height == want.height && size && size->width == want.width && size->height == want.height,
               "%s: %dx%d, upright, in the header too", name.c_str(), got->width, got->height);
        if (name.ends_with(".jpg")) {   // two decoders round their colours differently
            const Difference d = difference(got->rgb, want.rgb);
            const int limit = name.starts_with("exif_") ? 16 : 8;
            jpeg_most = std::max(jpeg_most, d.most);
            expect(d.most <= limit && (limit == 16 || d.mean <= 1), "%s: within %d levels of libjpeg-turbo (%d, mean %.3f)", name.c_str(),
                   limit, d.most, d.mean);
        } else {
            expect(got->rgb == want.rgb, "%s: the same pixels as Pillow's", name.c_str());
        }
    }
    for (int o = 1; o <= 8; ++o)
        expect(exif_orientation(data_file("exif_" + std::to_string(o) + ".jpg")) == o, "exif_%d.jpg: its orientation is read", o);
    {   // each orientation on six pixels, 3 wide and 2 high: a b c / d e f
        const char* want[] = {"abcdef", "cbafed", "fedcba", "defabc", "adbecf", "daebfc", "fcebda", "cfbead"};
        for (int o = 1; o <= 8; ++o) {
            Image in{3, 2, {}};
            for (const char c : std::string("abcdef")) in.rgb.insert(in.rgb.end(), 3, static_cast<uint8_t>(c));
            const Image out = apply_orientation(in, o);
            std::string got;
            for (size_t i = 0; i < out.rgb.size(); i += 3) got += static_cast<char>(out.rgb[i]);
            expect(got == want[o - 1] && out.width == (o >= 5 ? 2 : 3), "orientation %d: %s, want %s", o, got.c_str(), want[o - 1]);
        }
    }
    {   // every alpha with every colour
        bool right = true;
        for (int a = 0; a < 256; ++a)
            for (int c = 0; c < 256; ++c) {
                const uint8_t in[4] = {static_cast<uint8_t>(c), 0, 255, static_cast<uint8_t>(a)};
                uint8_t out[3];
                composite_on_white(in, 1, out);
                right = right && out[0] == std::lround((c * a + 255 * (255 - a)) / 255.0) && out[1] == 255 - a && out[2] == 255;
            }
        expect(right, "transparency on white, rounded, for every alpha and colour");
    }
    DecodeLimits alone;
    alone.ffmpeg = false;
    const auto png = data_file("exact_64x32.png"), webp = data_file("lossless_72x56.webp");
    DecodeLimits few = alone;
    few.max_pixels = 64 * 32 - 1;
    for (const auto& r : {decode_image(png, few).transform([](const Image&) { return 0; }), probe_image(png, few).transform([](const ImageSize&) { return 0; })})
        expect(!r && r.error().message == "picture of 64x32 pixels: above the limit of 2047 pixels", "the pixel limit: %s",
               r ? "passed" : r.error().message.c_str());
    DecodeLimits narrow = alone;
    narrow.max_side = 63;
    const auto side = decode_image(png, narrow);
    expect(!side && side.error().message == "picture of 64x32 pixels: a side above the limit of 63", "the side limit");
    expect(!decode_image(std::span(png).first(png.size() / 2), alone), "half a PNG is refused");
    const auto none = decode_image({});
    expect(!none && none.error().message == "empty picture" && !probe_image({}), "no bytes are refused");
    const auto unknown = decode_image(webp, alone);
    expect(!unknown && unknown.error().message == "not a JPEG, PNG, BMP or GIF picture" && !probe_image(webp, alone),
           "a WebP without ffmpeg is refused");
    std::vector<uint8_t> junk(5000);
    std::mt19937 rng(3);
    for (auto& v : junk) v = static_cast<uint8_t>(rng());
    expect(!decode_image(junk, alone) && !probe_image(junk, alone), "random bytes are refused");
    s.what = "PNG with alpha, BMP and GIF as Pillow decodes them, JPEG within " + std::to_string(jpeg_most) +
             " levels, EXIF 1 to 8, limits, broken input";
    if (!ffmpeg_available()) {
        s.what += "; WebP and TIFF skipped";
        return;
    }
    DecodeLimits small;
    small.max_pixels = 1000;
    expect(!decode_image(webp, small) && !probe_image(webp, small), "a WebP above the pixel limit is refused");
    expect(!decode_image(junk) && !probe_image(junk), "random bytes are refused by ffmpeg too");
    // An EXIF orientation in a WebP, which ffmpeg finds with the frame: the size before decoding is that of the pixels.
    // (An ffmpeg older than 8 passes it over in both.)
    const auto upright = decode_image(webp);
    for (const uint8_t o : {uint8_t{3}, uint8_t{6}}) {
        const auto file = webp_with_orientation(webp, o);
        const auto size = probe_image(file);
        const auto image = decode_image(file);
        if (!expect(upright && size && image, "a WebP with orientation %d: %s", o, image ? "read" : image.error().message.c_str())) continue;
        expect(size->width == image->width && size->height == image->height &&
                   (image->rgb == upright->rgb || image->rgb == apply_orientation(*upright, o).rgb),
               "a WebP with orientation %d: %dx%d before, %dx%d decoded", o, size->width, size->height, image->width, image->height);
    }
    s.what += "; WebP and TIFF through ffmpeg";
}

void test_video() {
    Section s{"video", "skipped"};
    const std::vector<int64_t> runs[] = {{}, {5}, {1, 2, 3}, {0, 6, 12, 17, 23, 29}, {0, 1, 2, 5, 9, 10, 29}, {4, 4, 5, 5, 5, 9}};
    const char* filters[] = {"select=''", "select='eq(n\\,5)'", "select='between(n\\,1\\,3)'",
                             "select='eq(n\\,0)+eq(n\\,6)+eq(n\\,12)+eq(n\\,17)+eq(n\\,23)+eq(n\\,29)'",
                             "select='between(n\\,0\\,2)+eq(n\\,5)+between(n\\,9\\,10)+eq(n\\,29)'",
                             "select='between(n\\,4\\,5)+eq(n\\,9)'"};
    for (size_t i = 0; i < std::size(runs); ++i)
        expect(select_filter(runs[i]) == filters[i], "the filter for a list: %s", select_filter(runs[i]).c_str());
    if (!ffmpeg_available()) return;

    const std::string clip = kData + "clip_160x120.mp4";
    const auto info = probe_video(clip);
    if (!expect(info && info->frames == 30 && info->fps == 10.0 && info->width == 160 && info->height == 120,
                "the clip has 30 frames at 10 a second, 160x120: %s", info ? "" : info.error().message.c_str()))
        return;
    const size_t frame_bytes = 160 * 120 * 3;
    const Frames all = all_frames(clip, frame_bytes);
    expect(all.size() == 30 && all[0] != all[1], "ffmpeg's full decode has 30 frames (%zu)", all.size());
    std::vector<int64_t> each;
    for (int64_t n = 0; n < 30; ++n) each.push_back(n);
    for (const auto& numbers : {each, runs[3], runs[4], runs[5], std::vector<int64_t>{0}, std::vector<int64_t>{29},
                                std::vector<int64_t>{3, 28, 29, 30, 45}})
        expect(frames_match(some_frames(clip, *info, numbers), all, numbers), "%zu frames from %lld to %lld are the right ones",
               numbers.size(), static_cast<long long>(numbers.front()), static_cast<long long>(numbers.back()));
    expect(some_frames(clip, *info, {}).transform([](const Frames& f) { return f.empty(); }).value_or(false), "no numbers, no frames");
    expect(!some_frames(clip, *info, {5, 3}) && !some_frames(clip, *info, {-1, 3}), "numbers that do not ascend from 0 are refused");
    const auto beyond = some_frames(clip, *info, {30, 31});
    expect(!beyond && beyond.error().message == "ffmpeg delivered no frame", "only numbers past the end: %s",
           beyond ? "frames" : beyond.error().message.c_str());
    const auto wrong = some_frames(clip, {120, 160, 30, 10}, {0});
    expect(!wrong && wrong.error().message == "a frame has 160x120 pixels, the file's header promises 120x160",
           "a frame of another size than promised: %s", wrong ? "frames" : wrong.error().message.c_str());
    DecodeLimits tight;
    tight.max_pixels = 160 * 120 - 1;
    const auto large = probe_video(clip, tight);
    expect(!large && large.error().message == "video frames of 160x120 pixels: above the limit of 19199", "the pixel limit");

    const std::string temp = temp_folder() + "/";
    // more numbers than a Windows command line holds: every other frame of 6000
    {
        const std::string longer = temp + "long.mp4";
        run_ffmpeg({"-f", "lavfi", "-i", "testsrc=size=32x32:rate=100:duration=60", "-c:v", "mpeg4", "-q:v", "2", longer});
        const auto li = probe_video(longer);
        expect(li && li->frames == 6000 && std::fabs(li->fps - 100) < 1e-6, "a long video has its 6000 frames");
        std::vector<int64_t> numbers;
        for (int64_t n = 1; n < 6000; n += 2) numbers.push_back(n);
        const Frames every = all_frames(longer, 32 * 32 * 3);
        expect(li && frames_match(some_frames(longer, *li, numbers), every, numbers), "3000 single frames of it are the right ones");
        // stopped after the last frame: the first 10 frames do not cost the other 5990
        double t = now_ms();
        expect(li && some_frames(longer, *li, {0, 9}).has_value(), "two early frames");
        const double early = now_ms() - t;
        t = now_ms();
        expect(li && some_frames(longer, *li, {0, 5999}).has_value(), "the first and the last");
        s.what = "30 frames each on its own, lists, a missing tail, 3000 of 6000 frames; frames 0 and 9 of 6000 in " +
                 std::to_string(static_cast<int>(early)) + " ms, 0 and 5999 in " + std::to_string(static_cast<int>(now_ms() - t)) + " ms";
        std::filesystem::remove(longer);
    }
    // an edit list (a cut copied without encoding it again): the 6 packets it discards are no frames
    {
        const std::string cut = temp + "cut.mp4";
        run_ffmpeg({"-ss", "0.55", "-i", clip, "-c", "copy", cut});
        const auto ci = probe_video(cut);
        const Frames cut_all = all_frames(cut, frame_bytes);
        const std::vector<int64_t> numbers = {0, 7, 15, 23};
        expect(ci && ci->frames == 24 && cut_all.size() == 24, "an edit list: 24 frames counted (%lld) and decoded (%zu)",
               ci ? static_cast<long long>(ci->frames) : -1, cut_all.size());
        expect(ci && frames_match(some_frames(cut, *ci, numbers), cut_all, numbers), "an edit list: the right frames");
        std::filesystem::remove(cut);
    }
    // turned by its display matrix: the size is that of the upright frames
    for (const int degrees : {90, 180, 270, 45}) {
        const std::string turned = temp + "turned.mp4";
        run_ffmpeg({"-display_rotation", std::to_string(degrees), "-i", clip, "-c", "copy", turned});
        const auto ti = probe_video(turned);
        const bool sideways = degrees == 90 || degrees == 270;
        expect(ti && ti->width == (sideways ? 120 : 160) && ti->height == (sideways ? 160 : 120) && ti->frames == 30,
               "turned by %d degrees: %dx%d", degrees, ti ? ti->width : 0, ti ? ti->height : 0);
        const Frames turned_all = all_frames(turned, frame_bytes);
        const std::vector<int64_t> numbers = {0, 12, 29};
        expect(ti && frames_match(some_frames(turned, *ti, numbers), turned_all, numbers) && turned_all[0] != all[0],
               "turned by %d degrees: the frames are upright", degrees);
        std::filesystem::remove(turned);
    }
    // what ffprobe says of a stream: the coded size, what is cut off, the turn
    {
        FrameSize f;
        for (const auto& [key, value] : {std::pair{"width", "320"}, {"height", "256"}, {"side_datum/frame_cropping:crop_top", "48"},
                                         {"side_datum/frame_cropping:crop_bottom", "40"}, {"side_datum/frame_cropping:crop_left", "60"},
                                         {"side_datum/frame_cropping:crop_right", "50"}, {"coded_side", "7"}, {"width", "N/A"}})
            f.field(key, value);
        expect(f.width() == 210 && f.height() == 168, "cut off: %dx%d", f.width(), f.height());
        f.field("side_datum/display_matrix:rotation", "-90");
        expect(f.width() == 168 && f.height() == 210, "and turned: %dx%d", f.width(), f.height());
    }
    // cut off by the file (an mp4's clap box): the size is that of the frames ffmpeg gives
    {
        auto bytes = cropped(read_file(clip), 100, 80);
        TempFile file;
        expect(file.write(bytes).has_value(), "a temporary file");
        const auto ci = probe_video(file.path());
        const std::vector<int64_t> numbers = {0, 12, 29};
        const auto frames = ci ? some_frames(file.path(), *ci, numbers) : Result<Frames>(fail("no size"));
        expect(ci && ci->frames == 30 && (ci->width == 100 ? ci->height == 80 : ci->width == 160 && ci->height == 120) && frames &&
                   frames->size() == 3,
               "a crop box: %dx%d, %s", ci ? ci->width : 0, ci ? ci->height : 0, frames ? "read" : frames.error().message.c_str());
    }
    // a broken tail: the header counts frames the decoder never gives, and the last one that came stands in
    {
        auto bytes = read_file(clip);
        const auto mdat = static_cast<size_t>(std::search(bytes.begin(), bytes.end(), std::begin("mdat"), std::end("mdat") - 1) - bytes.begin());
        const size_t from = mdat + 4 + (bytes.size() - mdat) / 2;
        std::fill_n(bytes.begin() + static_cast<ptrdiff_t>(from), std::min<size_t>(8000, bytes.size() - from), uint8_t{0});
        TempFile broken;
        expect(broken.write(bytes).has_value(), "a temporary file");
        const auto bi = probe_video(broken.path());
        const auto r = bi ? some_frames(broken.path(), *bi, each) : Result<Frames>(fail("no size"));
        const size_t decoded = all_frames(broken.path(), frame_bytes).size();
        expect(bi && bi->frames == 30 && r && r->size() == 30 && decoded > 0 && decoded < 30 && r->back() == (*r)[decoded - 1],
               "damaged data: %zu of 30 frames decoded, every number gets one: %s", decoded, r ? "yes" : r.error().message.c_str());
    }
    const auto png = probe_video(kData + "exact_64x32.png");
    expect(png && png->frames == 1 && png->width == 64, "a PNG is a video of one frame");
    expect(!probe_video(kData + "no_such_file.mp4"), "a missing file");
    const double t = now_ms();
    const auto remote = probe_video("http://127.0.0.1:9/x.mp4");
    expect(!remote && now_ms() - t < 10'000, "a URL is taken for a path and not found");
    TempFile junk, list;
    expect(junk.write(std::vector<uint8_t>(20'000, 0x55)).has_value() && !probe_video(junk.path()), "bytes that are no video");
    expect(list.write(bytes_of("#EXTM3U\n#EXTINF:1,\nhttp://127.0.0.1:9/x.ts\n")).has_value() && !probe_video(list.path()),
           "a playlist does not lead anywhere");
    DecodeLimits hurry;
    hurry.probe_ms = 1;
    const auto late = probe_video(clip, hurry);
    expect(!late && late.error().message == "ffprobe took more than 1 ms", "the time limit: %s", late ? "passed" : late.error().message.c_str());
}

}  // namespace nibbler::media::test
