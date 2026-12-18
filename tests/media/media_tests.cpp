// media_tests: the media component against tools/media/media_ref.py (a numpy rebuild of transformers' Qwen2-VL
// image and Qwen3-VL video processors, torchvision backend) and its golden data in data/: base64 and data: URLs,
// decoding, EXIF orientation, the size and sampling rules, resize and patch rows, a video through ffprobe and ffmpeg,
// and the time per picture. Prints what it checked; exit 0 if everything passed.
//   media_tests [base64] [decode] [rules] [patches] [video] [speed]      (no section named: all of them)
#ifdef _WIN32
#include <windows.h>
#else
#include "linux/win32_min.h"
#include <unistd.h>
#include "src/media/internal.h"
static inline int DeleteFileW(const wchar_t* p) { return ::unlink(fp4::media::detail::narrow(p).c_str()) == 0; }
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "src/media/internal.h"
#include "src/media/media.h"

#ifndef FP4_MEDIA_TEST_DIR
#error FP4_MEDIA_TEST_DIR must be set by CMake
#endif

namespace {

using namespace fp4::media;
namespace detail = fp4::media::detail;

long long g_checks = 0, g_fails = 0;

// Counts a check; prints the message only when it fails (at most 30 failure lines per run).
bool expect(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return true;
    if (++g_fails <= 30) {
        std::va_list ap;
        va_start(ap, fmt);
        std::printf("  FAIL ");
        std::vprintf(fmt, ap);
        std::printf("\n");
        va_end(ap);
    }
    return false;
}

double now_s() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double>(C::now().time_since_epoch()).count();
}

const std::string kDir = std::string(FP4_MEDIA_TEST_DIR) + "/data/";

std::vector<uint8_t> read_file(const std::string& path) {
    std::vector<uint8_t> out;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return out;
    uint8_t buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.insert(out.end(), buf, buf + n);
    std::fclose(f);
    return out;
}

// --- golden.bin: [u32 name length][name][u32 dtype][u32 ndim][i64 dims][data]

struct Array {
    int dtype = -1;   // 0 u8, 1 i32, 2 f32, 3 i64, 4 f64
    std::vector<int64_t> dims;
    std::vector<uint8_t> data;
    int64_t count() const {
        int64_t n = 1;
        for (auto d : dims) n *= d;
        return n;
    }
    template <class T>
    const T* as() const { return reinterpret_cast<const T*>(data.data()); }
};
std::map<std::string, Array> g_golden;

bool load_golden() {
    const auto b = read_file(kDir + "golden.bin");
    if (b.size() < 8 || std::memcmp(b.data(), "NBMG", 4) != 0) return false;
    uint32_t n;
    std::memcpy(&n, &b[4], 4);
    size_t p = 8;
    static const int kSize[5] = {1, 4, 4, 8, 8};
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t len, dt, nd;
        std::memcpy(&len, &b[p], 4);
        std::string name(reinterpret_cast<const char*>(&b[p + 4]), len);
        p += 4 + len;
        std::memcpy(&dt, &b[p], 4);
        std::memcpy(&nd, &b[p + 4], 4);
        p += 8;
        Array a;
        a.dtype = int(dt);
        a.dims.resize(nd);
        std::memcpy(a.dims.data(), &b[p], 8 * nd);
        p += 8 * nd;
        const size_t bytes = size_t(a.count()) * size_t(kSize[dt]);
        if (p + bytes > b.size()) return false;
        a.data.assign(b.begin() + std::ptrdiff_t(p), b.begin() + std::ptrdiff_t(p + bytes));
        p += bytes;
        g_golden[name] = std::move(a);
    }
    return true;
}

const Array& golden(const std::string& name) {
    static const Array empty;
    auto it = g_golden.find(name);
    expect(it != g_golden.end(), "golden.bin has no '%s'", name.c_str());
    return it == g_golden.end() ? empty : it->second;
}

uint64_t fnv1a(const void* p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

struct Diff {
    int max = 0;
    double mean = 0, frac = 0;
};
Diff diff(const uint8_t* a, const uint8_t* b, size_t n) {
    Diff d;
    long long sum = 0, differ = 0;
    for (size_t i = 0; i < n; ++i) {
        const int v = std::abs(int(a[i]) - int(b[i]));
        d.max = std::max(d.max, v);
        sum += v;
        differ += v != 0;
    }
    d.mean = n ? double(sum) / double(n) : 0;
    d.frac = n ? double(differ) / double(n) : 0;
    return d;
}

Image load_image(const std::string& file, const DecodeLimits& limits = {}) {
    auto r = decode_image(read_file(kDir + file), limits);
    expect(bool(r), "decode %s: %s", file.c_str(), r ? "" : r.error().message.c_str());
    return r ? std::move(*r) : Image{};
}

std::string encode_base64(const std::vector<uint8_t>& b) {
    static const char* k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string s;
    size_t i = 0;
    for (; i + 3 <= b.size(); i += 3) {
        const uint32_t v = uint32_t(b[i]) << 16 | uint32_t(b[i + 1]) << 8 | b[i + 2];
        s += k[v >> 18];
        s += k[(v >> 12) & 63];
        s += k[(v >> 6) & 63];
        s += k[v & 63];
    }
    if (b.size() - i == 1) {
        const uint32_t v = uint32_t(b[i]) << 16;
        s += k[v >> 18];
        s += k[(v >> 12) & 63];
        s += "==";
    } else if (b.size() - i == 2) {
        const uint32_t v = uint32_t(b[i]) << 16 | uint32_t(b[i + 1]) << 8;
        s += k[v >> 18];
        s += k[(v >> 12) & 63];
        s += k[(v >> 6) & 63];
        s += '=';
    }
    return s;
}

std::vector<uint8_t> bytes_of(std::string_view s) { return {s.begin(), s.end()}; }

// ------------------------------------------------------------------------------------------------ base64

void test_base64() {
    const long long f0 = g_fails, c0 = g_checks;
    const std::pair<const char*, const char*> good[] = {
        {"", ""},          {"Zg==", "f"},          {"Zg", "f"},           {"Zm8=", "fo"},
        {"Zm8", "fo"},     {"Zm9v", "foo"},        {"Zm9vYg==", "foob"},  {"Zm9vYmE=", "fooba"},
        {"Zm9vYmFy", "foobar"}, {"Zm9v\r\nYm Fy\t", "foobar"}};
    for (auto [in, want] : good) {
        auto r = decode_base64(in);
        expect(r && *r == bytes_of(want), "base64 '%s'", in);
    }
    for (const char* bad : {"Zm9v!", "Z", "Zg=", "Zg===", "Zg==Zg==", "Zm9vY", "Zm=9v"})
        expect(!decode_base64(bad), "base64 '%s' must be refused", bad);
    auto u = decode_base64("-_8=");
    expect(u && *u == std::vector<uint8_t>{0xfb, 0xff}, "URL-safe base64");
    std::mt19937 rng(7);
    for (int i = 0; i < 300; ++i) {
        std::vector<uint8_t> b(rng() % 400);
        for (auto& v : b) v = uint8_t(rng());
        auto r = decode_base64(encode_base64(b));
        expect(r && *r == b, "base64 round trip of %zu bytes", b.size());
    }
    auto d = parse_data_url("data:image/png;base64,iVBORw0KGgo=");
    expect(d && d->mime == "image/png" && d->bytes == std::vector<uint8_t>{0x89, 'P', 'N', 'G', 13, 10, 26, 10},
           "data URL image/png");
    d = parse_data_url("DATA:Image/JPEG;name=a.jpg;BASE64,/9j/");
    expect(d && d->mime == "image/jpeg" && d->bytes == std::vector<uint8_t>{0xff, 0xd8, 0xff},
           "data URL with parameters, upper case");
    d = parse_data_url("data:,Hello%2C%20World%21");
    expect(d && d->mime.empty() && d->bytes == bytes_of("Hello, World!"), "data URL percent-encoded");
    d = parse_data_url("data:text/plain;charset=utf-8,%E2%82%ac%");
    expect(d && d->bytes == std::vector<uint8_t>{0xe2, 0x82, 0xac, '%'}, "data URL percent bytes");
    for (const char* bad : {"http://x/y.png", "data:image/png;base64", "data:image/png;base64,@@@@", "dat"})
        expect(!parse_data_url(bad), "data URL '%s' must be refused", bad);
    // a real PNG through a data URL decodes as the file does
    const auto png = read_file(kDir + "exact_64x32.png");
    auto url = parse_data_url("data:image/png;base64," + encode_base64(png));
    expect(url && url->bytes == png, "PNG through a data URL");
    std::printf("base64: %lld checks, %lld failed (RFC 4648 vectors, bad input, 300 round trips, data: URLs)\n",
                g_checks - c0, g_fails - f0);
}

// ------------------------------------------------------------------------------------------------ decode

void test_decode() {
    const long long f0 = g_fails, c0 = g_checks;
    // PNG with alpha: composited onto white exactly
    {
        Image img = load_image("alpha_48x40.png");
        const Array& g = golden("alpha/rgb");
        expect(img.width == 48 && img.height == 40 && img.rgb.size() == g.data.size() &&
                   std::memcmp(img.rgb.data(), g.data.data(), g.data.size()) == 0,
               "alpha PNG composited onto white");
    }
    // BMP and palette GIF: exact
    for (const char* name : {"bmp", "gif"}) {
        Image img = load_image(std::string("small_24x16.") + name);
        const Array& g = golden(std::string(name) + "/rgb");
        expect(img.width == 24 && img.height == 16 && img.rgb.size() == g.data.size() &&
                   std::memcmp(img.rgb.data(), g.data.data(), g.data.size()) == 0,
               "%s decodes as PIL decodes it", name);
    }
    // JPEG: stb_image against libjpeg-turbo (PIL)
    Diff jd;
    {
        Image img = load_image("photo_120x80.jpg");
        const Array& g = golden("jpeg/pil_decoded");
        if (expect(img.width == 120 && img.height == 80 && img.rgb.size() == g.data.size(), "JPEG size")) {
            jd = diff(img.rgb.data(), g.data.data(), g.data.size());
            expect(jd.max <= 8 && jd.mean <= 1.0, "JPEG within 8 levels (mean 1) of libjpeg-turbo: max %d mean %.3f",
                   jd.max, jd.mean);
        }
    }
    // EXIF orientation 1..8 as PIL's exif_transpose
    int exif_max = 0;
    for (int o = 1; o <= 8; ++o) {
        const std::string file = "exif_" + std::to_string(o) + ".jpg";
        const auto bytes = read_file(kDir + file);
        expect(detail::exif_orientation(bytes) == o, "%s: orientation tag read", file.c_str());
        Image img = load_image(file);
        const Array& g = golden("exif/" + std::to_string(o));
        if (!expect(g.dims.size() == 3 && img.height == g.dims[0] && img.width == g.dims[1],
                    "%s: upright size %dx%d", file.c_str(), img.width, img.height))
            continue;
        const Diff d = diff(img.rgb.data(), g.data.data(), g.data.size());
        exif_max = std::max(exif_max, d.max);
        expect(d.max <= 16, "%s: pixels as PIL's exif_transpose (max diff %d)", file.c_str(), d.max);
        auto size = probe_image(bytes);
        expect(size && size->width == img.width && size->height == img.height, "%s: probe_image", file.c_str());
    }
    // formats stb_image cannot read: ffmpeg
    if (ffmpeg_available()) {
        const auto webp = read_file(kDir + "lossless_72x56.webp");
        auto img = decode_image(webp);
        const Array& g = golden("webp/rgb");
        expect(img && img->width == 72 && img->height == 56 && img->rgb.size() == g.data.size() &&
                   std::memcmp(img->rgb.data(), g.data.data(), g.data.size()) == 0,
               "lossless WebP through ffmpeg: exact (%s)", img ? "" : img.error().message.c_str());
        auto size = probe_image(webp);
        expect(size && size->width == 72 && size->height == 56, "WebP size through ffprobe");
        auto tiff = decode_image(read_file(kDir + "small_24x16.tiff"));
        const Array& gt = golden("bmp/rgb");   // the same picture
        expect(tiff && tiff->width == 24 && tiff->height == 16 &&
                   std::memcmp(tiff->rgb.data(), gt.data.data(), gt.data.size()) == 0,
               "LZW TIFF through ffmpeg: exact (%s)", tiff ? "" : tiff.error().message.c_str());
        DecodeLimits small;
        small.max_pixels = 1000;
        expect(!decode_image(webp, small), "WebP above the pixel limit refused");
        DecodeLimits no_ffmpeg;
        no_ffmpeg.allow_ffmpeg = false;
        expect(!decode_image(webp, no_ffmpeg), "WebP refused without ffmpeg");
    } else {
        std::printf("  SKIP WebP: ffmpeg or ffprobe not on PATH\n");
    }
    // limits and broken input
    const auto png = read_file(kDir + "down_257x171.png");
    DecodeLimits lim;
    lim.max_pixels = 257 * 171 - 1;
    auto r = decode_image(png, lim);
    expect(!r && r.error().message.find("limit") != std::string::npos, "pixel limit checked before decoding");
    lim = {};
    lim.max_side = 256;
    expect(!decode_image(png, lim), "side limit");
    DecodeLimits stb_only;
    stb_only.allow_ffmpeg = false;
    expect(!decode_image(std::span(png).first(png.size() / 2), stb_only), "truncated PNG refused");
    expect(!decode_image({}), "empty input refused");
    std::vector<uint8_t> junk(5000);
    std::mt19937 rng(3);
    for (auto& v : junk) v = uint8_t(rng());
    expect(!decode_image(junk, stb_only), "random bytes refused");
    if (ffmpeg_available()) {
        auto jr = decode_image(junk);
        expect(!jr, "random bytes refused by ffmpeg too");
    }
    std::printf("decode: %lld checks, %lld failed (PNG alpha, BMP, GIF, WebP, TIFF exact; JPEG stb vs libjpeg-turbo max %d "
                "mean %.3f, %.1f%% of values differ; EXIF 1-8 max %d; limits, broken input)\n",
                g_checks - c0, g_fails - f0, jd.max, jd.mean, 100 * jd.frac, exif_max);
}

// ------------------------------------------------------------------------------------------------ rules

void test_rules() {
    const long long f0 = g_fails, c0 = g_checks;
    const Array& img = golden("rules/image");
    int64_t n = img.dims.empty() ? 0 : img.dims[0];
    for (int64_t i = 0; i < n; ++i) {
        const int32_t* r = img.as<int32_t>() + i * 6;
        auto s = smart_resize(r[0], r[1], r[2], r[3]);
        const bool ok = r[4] < 0 ? !s : (s && s->height == r[4] && s->width == r[5]);
        expect(ok, "smart_resize(%d, %d, min %d, max %d): got %dx%d, want %dx%d", r[0], r[1], r[2], r[3],
               s ? s->height : -1, s ? s->width : -1, r[4], r[5]);
    }
    const Array& vid = golden("rules/video");
    const int64_t nv = vid.dims.empty() ? 0 : vid.dims[0];
    for (int64_t i = 0; i < nv; ++i) {
        const int32_t* r = vid.as<int32_t>() + i * 8;
        VideoOptions o;
        o.min_pixels = r[3];
        o.max_pixels = r[4];
        o.cap_pixels_per_frame = r[5] != 0;
        auto s = smart_resize_video(r[0], r[1], r[2], o.min_pixels, video_pixel_budget(r[0], o));
        const bool ok = r[6] < 0 ? !s : (s && s->height == r[6] && s->width == r[7]);
        expect(ok, "video smart_resize(%d frames, %d, %d, cap %d): got %dx%d, want %dx%d", r[0], r[1], r[2], r[5],
               s ? s->height : -1, s ? s->width : -1, r[6], r[7]);
    }
    // frame sampling and timestamps
    const Array& rows = golden("sample/rows");
    const Array& fps = golden("sample/fps");
    const Array& idx = golden("sample/indices");
    const Array& ts = golden("sample/timestamps");
    size_t ip = 0, tp = 0;
    const int64_t ns = rows.dims.empty() ? 0 : rows.dims[0];
    for (int64_t i = 0; i < ns && ip <= size_t(idx.count()); ++i) {
        const int64_t total = rows.as<int64_t>()[2 * i], count = rows.as<int64_t>()[2 * i + 1];
        const double vfps = fps.as<double>()[i];
        const auto got = sample_frame_indices(total, vfps, {});
        bool same = int64_t(got.size()) == count;
        for (int64_t k = 0; same && k < count; ++k) same = got[size_t(k)] == idx.as<int32_t>()[ip + size_t(k)];
        expect(same, "sampling %lld frames at %.4f fps: %zu frames", (long long)total, vfps, got.size());
        const auto t = frame_timestamps(got, vfps);
        const size_t nt = size_t(count + 1) / 2;
        bool tsame = t.size() == nt;
        for (size_t k = 0; tsame && k < nt; ++k) tsame = t[k] == ts.as<double>()[tp + k];
        expect(tsame, "timestamps of %lld frames at %.4f fps", (long long)total, vfps);
        ip += size_t(count);
        tp += nt;
    }
    const std::pair<double, const char*> texts[] = {{0.25, "<0.2 seconds>"}, {0.35, "<0.3 seconds>"},
                                                    {1.45, "<1.4 seconds>"}, {2.6, "<2.6 seconds>"},
                                                    {0.05, "<0.1 seconds>"}, {1234.55, "<1234.5 seconds>"},
                                                    {0.0, "<0.0 seconds>"},  {9.95, "<9.9 seconds>"}};
    for (auto [v, want] : texts)
        expect(timestamp_text(v) == want, "timestamp_text(%.17g) = '%s', want '%s'", v, timestamp_text(v).c_str(),
               want);
    // token counts of common sizes with the checkpoint's limits
    auto p = plan_image(1920, 1080);
    expect(p && p->width == 1920 && p->height == 1088 && p->grid.h == 68 && p->grid.w == 120 && p->tokens() == 2040,
           "1920x1080: 1920x1088, 2040 tokens");
    p = plan_image(4000, 3000);
    expect(p && p->width == 4000 && p->height == 3008 && p->tokens() == 11750, "4000x3000: 4000x3008, 11750 tokens");
    expect(!plan_image(10, 2500), "aspect ratio above 200 refused");
    p = plan_image(40, 23);
    expect(p && p->width == 352 && p->height == 224 && p->tokens() == 77, "40x23: scaled up to 352x224, 77 tokens");
    // the per-frame cap on a 10-second 1920x1080 clip (20 sampled frames), the example of docs/spec/17 5.3
    VideoOptions cap_off;
    cap_off.cap_pixels_per_frame = false;
    auto off = smart_resize_video(20, 1080, 1920, cap_off.min_pixels, video_pixel_budget(20, cap_off));
    auto on = smart_resize_video(20, 1080, 1920, 4096, video_pixel_budget(20, VideoOptions{}));
    expect(off && off->width == 1472 && off->height == 832 && on && on->width == 1152 && on->height == 640,
           "20 frames of 1920x1080: 1472x832 without the per-frame cap, 1152x640 with it");
    std::printf("rules: %lld checks, %lld failed (%lld image sizes, %lld video sizes, %lld sampling cases with "
                "timestamps, timestamp text, token counts)\n",
                g_checks - c0, g_fails - f0, (long long)n, (long long)nv, (long long)ns);
}

// ------------------------------------------------------------------------------------------------ patches

void test_patches() {
    const long long f0 = g_fails, c0 = g_checks;
    // the normalisation table, bit for bit
    const Array& table = golden("norm/table");
    expect(table.count() == 256 && std::memcmp(table.data.data(), detail::normalize_table(), 1024) == 0,
           "(x - 127.5) / 127.5 in float32, bit for bit");
    const float* lut = detail::normalize_table();
    // 64x32 without resize: every value of the 8 rows (flatten order, time repeat)
    Image exact = load_image("exact_64x32.png");
    ImageOptions small_min;
    small_min.min_pixels = 1024;
    auto pe = preprocess_image(exact, small_min);
    const Array& bytes = golden("exact/patch_bytes");
    if (expect(pe && pe->rows == 8 && pe->grid.t == 1 && pe->grid.h == 2 && pe->grid.w == 4 && pe->tokens() == 2,
               "64x32: grid 1x2x4, 8 rows, 2 tokens")) {
        int bad = 0;
        for (int64_t k = 0; k < bytes.count(); ++k)
            bad += std::memcmp(&pe->values[size_t(k)], &lut[bytes.data[size_t(k)]], 4) != 0;
        expect(bad == 0, "64x32: all 12288 values in transformers' order (%d differ)", bad);
    }
    // two different frames: the time axis inside a row
    {
        const Array& f2 = golden("exact/frame2");
        const uint8_t* frames[2] = {exact.rgb.data(), f2.data.data()};
        std::vector<float> out(8 * kRowValues);
        detail::write_patches(frames, 64, 32, out.data());
        const Array& vb = golden("exact/video_patch_bytes");
        int bad = 0;
        for (int64_t k = 0; k < vb.count(); ++k) bad += std::memcmp(&out[size_t(k)], &lut[vb.data[size_t(k)]], 4) != 0;
        expect(bad == 0, "2 frames: rows as Qwen3VLVideoProcessor.patchify (%d differ)", bad);
    }
    // resized cases: exact against the torchvision rebuild, and the difference to PIL's bicubic
    std::string pil_note;
    for (auto [name, file] : {std::pair{"down", "down_257x171.png"}, {"up", "up_40x23.png"},
                              {"large", "large_1000x700.png"}}) {
        const std::string n = name;
        Image img = load_image(file);
        const Array& lim = golden(n + "/limits");
        ImageOptions o;
        o.min_pixels = lim.as<int64_t>()[0];
        o.max_pixels = lim.as<int64_t>()[1];
        auto plan = plan_image(img.width, img.height, o);
        const Array& grid = golden(n + "/grid");
        if (!expect(plan && plan->grid.t == grid.as<int64_t>()[0] && plan->grid.h == grid.as<int64_t>()[1] &&
                        plan->grid.w == grid.as<int64_t>()[2],
                    "%s: grid", name))
            continue;
        std::vector<uint8_t> resized(size_t(plan->width) * plan->height * 3);
        detail::resize_rgb(img.rgb.data(), img.width, img.height, resized.data(), plan->width, plan->height);
        const Array& want = golden(n + "/resized");
        const Diff d = diff(resized.data(), want.data.data(), std::min(resized.size(), want.data.size()));
        expect(resized.size() == want.data.size() && d.max == 0,
               "%s: %dx%d -> %dx%d bit-exact with torchvision's antialiased bicubic (max diff %d, %.2f%% differ)",
               name, img.width, img.height, plan->width, plan->height, d.max, 100 * d.frac);
        auto p = preprocess_image(img, o);
        expect(p && fnv1a(p->values.get(), size_t(p->rows) * kRowValues * 4) ==
                        uint64_t(golden(n + "/patch_hash").as<int64_t>()[0]),
               "%s: patch rows bit-exact (hash)", name);
        if (g_golden.count(n + "/pil")) {
            const Array& pil = golden(n + "/pil");
            const Diff dp = diff(resized.data(), pil.data.data(), pil.data.size());
            expect(dp.max <= 1, "%s: within 1 level of PIL's bicubic (max %d)", name, dp.max);
            char buf[160];
            std::snprintf(buf, sizeof buf, "%s%s max %d, %.2f%% of values", pil_note.empty() ? "" : "; ", name, dp.max,
                          100 * dp.frac);
            pil_note += buf;
        }
        // into a caller's buffer: the same values; a short buffer or a foreign plan is refused
        if (p) {
            std::vector<float> buf(size_t(plan->rows()) * kRowValues);
            auto w = write_image_patches(img, *plan, buf);
            expect(w && std::memcmp(buf.data(), p->values.get(), buf.size() * 4) == 0, "%s: write_image_patches",
                   name);
            expect(!write_image_patches(img, *plan, std::span(buf).first(buf.size() - 1)), "%s: short buffer", name);
        }
    }
    // a JPEG end to end: stb decode + resize against PIL decode + resize
    Diff je;
    {
        Image img = load_image("photo_120x80.jpg");
        ImageOptions o;
        o.min_pixels = 1024;
        o.max_pixels = 4096;
        auto plan = plan_image(img.width, img.height, o);
        const Array& want = golden("jpeg/resized_from_pil");
        if (expect(plan && size_t(plan->width) * plan->height * 3 == want.data.size(), "JPEG plan")) {
            std::vector<uint8_t> resized(want.data.size());
            detail::resize_rgb(img.rgb.data(), img.width, img.height, resized.data(), plan->width, plan->height);
            je = diff(resized.data(), want.data.data(), resized.size());
            expect(je.max <= 4, "JPEG decoded and resized within 4 levels of PIL + torchvision (max %d)", je.max);
        }
    }
    // weights: each output's int16 weights sum to about 2^precision
    bool sums = true;
    for (auto [a, b] : {std::pair{1000, 96}, {23, 96}, {4000, 37}, {100, 99}}) {
        const auto t = detail::resize_taps(a, b);
        for (int i = 0; i < b; ++i) {
            int s = 0;
            for (int j = 0; j < t.count[size_t(i)]; ++j) s += t.weights[size_t(i) * t.stride + j];
            sums = sums && std::abs(s - (1 << t.precision)) <= t.count[size_t(i)];
        }
    }
    expect(sums, "int16 weights sum to 2^precision");
    std::printf("patches: %lld checks, %lld failed (normalisation, flatten order, time axis, 3 resized pictures "
                "bit-exact; vs PIL's bicubic: %s differ; JPEG end to end max %d, mean %.3f)\n",
                g_checks - c0, g_fails - f0, pil_note.c_str(), je.max, je.mean);
}

// ------------------------------------------------------------------------------------------------ video

// Frames back from patch rows (inverse of the normalisation), CHW per frame, to name the frame that differs.
std::vector<std::vector<uint8_t>> unpatchify(const Patches& p) {
    const int gh = p.grid.h, gw = p.grid.w, w = gw * kPatch, h = gh * kPatch;
    std::vector<std::vector<uint8_t>> frames(size_t(p.grid.t) * kTemporalPatch,
                                             std::vector<uint8_t>(size_t(3) * w * h));
    int64_t r = 0;
    for (int t = 0; t < p.grid.t; ++t)
        for (int bh = 0; bh < gh / 2; ++bh)
            for (int bw = 0; bw < gw / 2; ++bw)
                for (int mh = 0; mh < 2; ++mh)
                    for (int mw = 0; mw < 2; ++mw, ++r) {
                        const float* row = &p.values[size_t(r) * kRowValues];
                        for (int c = 0; c < 3; ++c)
                            for (int tt = 0; tt < 2; ++tt)
                                for (int y = 0; y < 16; ++y)
                                    for (int x = 0; x < 16; ++x) {
                                        const float v = row[((c * 2 + tt) * 16 + y) * 16 + x];
                                        const int py = (bh * 2 + mh) * 16 + y, px = (bw * 2 + mw) * 16 + x;
                                        frames[size_t(t * 2 + tt)][(size_t(c) * h + py) * w + px] =
                                            uint8_t(std::lround(v * 127.5f + 127.5f));
                                    }
                    }
    return frames;
}

void test_video() {
    const long long f0 = g_fails, c0 = g_checks;
    if (!ffmpeg_available()) {
        std::printf("video: SKIP (ffmpeg or ffprobe not on PATH)\n");
        return;
    }
    const std::string clip = kDir + "clip_160x120.mp4";
    const double t0 = now_s();
    auto info = probe_video(clip);
    const double probe_ms = (now_s() - t0) * 1e3;
    const Array& meta = golden("clip/meta");
    if (!expect(info && info->frames == int64_t(meta.as<double>()[0]) && info->fps == meta.as<double>()[1] &&
                    info->width == 160 && info->height == 120,
                "probe: %lld frames at %.6f fps, %dx%d", info ? (long long)info->frames : -1L, info ? info->fps : 0,
                info ? info->width : 0, info ? info->height : 0))
        return;
    const Array& gidx = golden("clip/indices");
    double run_ms = 0;
    for (const char* tag : {"default", "small"}) {
        const std::string t = tag;
        const Array& lim = golden("clip/" + t + "/limits");
        VideoOptions o;
        o.min_pixels = lim.as<int64_t>()[0];
        o.max_pixels = lim.as<int64_t>()[1];
        o.cap_pixels_per_frame = lim.as<int64_t>()[2] != 0;
        auto plan = plan_video(*info, o);
        const Array& grid = golden("clip/" + t + "/grid");
        expect(plan && plan->frame_indices.size() == size_t(gidx.count()) &&
                   std::equal(plan->frame_indices.begin(), plan->frame_indices.end(), gidx.as<int64_t>()) &&
                   plan->grid.t == grid.as<int64_t>()[0] && plan->grid.h == grid.as<int64_t>()[1] &&
                   plan->grid.w == grid.as<int64_t>()[2],
               "%s: plan (frames, grid)", tag);
        const double a = now_s();
        auto v = preprocess_video(clip, o);
        run_ms = std::max(run_ms, (now_s() - a) * 1e3);
        if (!expect(bool(v), "%s: preprocess_video: %s", tag, v ? "" : v.error().message.c_str())) continue;
        expect(v->missing_frames == 0, "%s: all sampled frames delivered", tag);
        expect(fnv1a(v->patches.values.get(), size_t(v->patches.rows) * kRowValues * 4) ==
                   uint64_t(golden("clip/" + t + "/patch_hash").as<int64_t>()[0]),
               "%s: patch rows bit-exact with the reference (hash)", tag);
        const auto frames = unpatchify(v->patches);
        const Array& fh = golden("clip/" + t + "/frame_hash");
        for (size_t k = 0; k < frames.size() && k < size_t(fh.count()); ++k)
            expect(fnv1a(frames[k].data(), frames[k].size()) == uint64_t(fh.as<int64_t>()[k]),
                   "%s: frame %zu (index %lld) bit-exact", tag, k, (long long)v->plan.frame_indices[k]);
        if (t == "small") {
            const Array& ff = golden("clip/small/first_frame");
            const Diff d = diff(frames[0].data(), ff.data.data(), ff.data.size());
            expect(d.max == 0, "small: first frame pixels (max diff %d)", d.max);
        }
        if (t == "default") {
            const char* want[] = {"<0.3 seconds>", "<1.4 seconds>", "<2.6 seconds>"};
            bool ok = v->plan.timestamps.size() == 3;
            for (size_t k = 0; ok && k < 3; ++k) ok = timestamp_text(v->plan.timestamps[k]) == want[k];
            expect(ok, "timestamps 0.3 / 1.4 / 2.6 seconds");
            expect(v->plan.tokens_per_step() == 20 && v->plan.tokens() == 60, "tokens: 20 per step, 60 in all");
            auto vb = preprocess_video_bytes(read_file(clip), o);
            expect(vb && vb->patches.rows == v->patches.rows &&
                       std::memcmp(vb->patches.values.get(), v->patches.values.get(),
                                   size_t(v->patches.rows) * kRowValues * 4) == 0,
                   "from bytes (a temporary file): the same rows");
        }
    }
    // an odd count of frames: the last one repeated
    {
        VideoOptions o;
        o.fps = 1.5;   // 30 frames at 10 fps -> int(4.5) = 4 -> min 4; use min_frames 5 to force an odd count
        o.min_frames = 5;
        auto v = preprocess_video(clip, o);
        expect(v && v->plan.frame_indices.size() == 5 && v->plan.grid.t == 3 && v->plan.timestamps.size() == 3,
               "5 frames: 3 temporal patches");
        if (v) {
            const auto frames = unpatchify(v->patches);
            expect(frames[4] == frames[5], "5 frames: the last one repeated");
        }
    }
    // an edit list (a cut copied without re-encoding): the 6 packets it discards are not frames
    {
        detail::TempFile f;
        if (f.write(std::vector<uint8_t>{0})) {
            const std::wstring cut = f.path() + L".mp4";
            const std::vector<std::wstring> args = {L"-hide_banner", L"-nostdin", L"-v", L"error", L"-y", L"-ss",
                                                    L"0.55", L"-i", detail::widen(clip), L"-c", L"copy", cut};
            auto r = detail::run_program(detail::ffmpeg_exe(), args, [](std::span<const uint8_t>) { return true; },
                                         30000);
            auto ci = probe_video(detail::narrow(cut));
            auto cv = preprocess_video(detail::narrow(cut));
            expect(r && r->exit_code == 0 && ci && ci->frames == 24, "edit list: 24 frames counted (%lld)",
                   ci ? (long long)ci->frames : -1L);
            expect(cv && cv->missing_frames == 0 && cv->plan.frame_indices.back() == 23,
                   "edit list: every sampled frame delivered");
            DeleteFileW(cut.c_str());
            // a display matrix of 90 degrees: the probe already says 120x160, the plan made from it holds
            const std::wstring rot = f.path() + L".rot.mp4";
            const std::vector<std::wstring> rargs = {L"-hide_banner", L"-nostdin", L"-v", L"error", L"-y",
                                                     L"-display_rotation", L"90", L"-i", detail::widen(clip), L"-c",
                                                     L"copy", rot};
            r = detail::run_program(detail::ffmpeg_exe(), rargs, [](std::span<const uint8_t>) { return true; }, 30000);
            auto ri = probe_video(detail::narrow(rot));
            auto rp = ri ? plan_video(*ri) : fp4::Result<VideoPlan>(std::unexpected(ri.error()));
            auto rv = preprocess_video(detail::narrow(rot));
            expect(ri && ri->width == 120 && ri->height == 160 && ri->rotation % 180 != 0,
                   "rotated clip probed as 120x160 (rotation %d)", ri ? ri->rotation : 0);
            expect(rp && rv && rv->patches.width == rp->width && rv->patches.height == rp->height &&
                       rv->patches.height > rv->patches.width,
                   "rotated clip: frames upright, as planned from the probe");
            DeleteFileW(rot.c_str());
        }
    }
    // errors: not a video, a missing file, a URL (never fetched: always a local path)
    auto png = preprocess_video(kDir + "exact_64x32.png");
    expect(!png, "a one-frame 'video' (a PNG) is refused: %s", png ? "" : png.error().message.c_str());
    expect(!preprocess_video(kDir + "no_such_file.mp4"), "missing file");
    const double u0 = now_s();
    expect(!probe_video("http://127.0.0.1:9/x.mp4"), "a URL is read as a local path and not found");
    expect(now_s() - u0 < 10, "the URL path did not wait on the network");
    std::vector<uint8_t> junk(20000, 0x55);
    expect(!preprocess_video_bytes(junk), "junk bytes refused");
    std::printf("video: %lld checks, %lld failed (probe %.0f ms; clip of %lld frames at %.1f fps; sampling, grid, "
                "timestamps, frames and rows bit-exact; preprocess %.0f ms)\n",
                g_checks - c0, g_fails - f0, probe_ms, (long long)info->frames, info->fps, run_ms);
}

// ------------------------------------------------------------------------------------------------ speed

Image synthetic(int w, int h) {
    Image img;
    img.width = w;
    img.height = h;
    img.rgb.resize(size_t(w) * h * 3);
    uint32_t s = 12345;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            uint8_t* p = &img.rgb[(size_t(y) * w + x) * 3];
            p[0] = uint8_t(x * 255 / w + (s & 7));
            p[1] = uint8_t(y * 255 / h + ((s >> 3) & 7));
            p[2] = uint8_t((x ^ y) + ((s >> 6) & 7));
        }
    return img;
}

double best_ms(int reps, const auto& f) {
    double best = 1e30;
    for (int i = 0; i < reps; ++i) {
        const double a = now_s();
        f();
        best = std::min(best, (now_s() - a) * 1e3);
    }
    return best;
}

// A JPEG of w x h from ffmpeg's testsrc2 (a busy picture), into %TEMP%; empty if ffmpeg is missing.
std::vector<uint8_t> make_jpeg(int w, int h) {
    if (!ffmpeg_available()) return {};
    detail::TempFile f;
    if (!f.write(std::vector<uint8_t>{0})) return {};
    const std::wstring out = f.path() + L".jpg";
    const std::vector<std::wstring> args = {
        L"-hide_banner", L"-nostdin", L"-v", L"error", L"-y", L"-f", L"lavfi", L"-i",
        L"testsrc2=size=" + std::to_wstring(w) + L"x" + std::to_wstring(h) + L":rate=1", L"-frames:v", L"1",
        L"-q:v", L"3", L"-pix_fmt", L"yuvj420p", out};
    auto r = detail::run_program(detail::ffmpeg_exe(), args, [](std::span<const uint8_t>) { return true; }, 30000);
    std::vector<uint8_t> bytes = read_file(detail::narrow(out));
    DeleteFileW(out.c_str());
    return r ? bytes : std::vector<uint8_t>{};
}

void test_speed() {
    std::printf("speed (CPU, best of 3; %u hardware threads):\n", std::thread::hardware_concurrency());
    ImageOptions server;
    server.max_pixels = 1 << 20;   // an example of a smaller limit the server may set
    for (auto [w, h] : {std::pair{1920, 1080}, {4000, 3000}}) {
        const Image img = synthetic(w, h);
        for (const ImageOptions& opt : {ImageOptions{}, server}) {
            auto plan = plan_image(w, h, opt);
            if (!plan) continue;
            double ms[2] = {};
            int threads[2] = {1, 8};
            for (int k = 0; k < 2; ++k) {
                detail::set_max_threads(threads[k]);
                ms[k] = best_ms(3, [&] { auto p = preprocess_image(img, opt); });
            }
            detail::set_max_threads(8);
            std::printf("  preprocess %dx%d, max_pixels %lld -> %dx%d, %lld tokens, %.1f MB of rows: %.1f ms on 8 "
                        "threads, %.1f ms on 1\n",
                        w, h, (long long)opt.max_pixels, plan->width, plan->height, (long long)plan->tokens(),
                        double(plan->rows()) * kRowValues * 4 / 1e6, ms[1], ms[0]);
        }
        if (w == 4000) {   // what threads buy: the knee behind max_threads() = 8
            std::printf("  threads for 4000x3000 at the checkpoint's limits:");
            for (int t : {1, 2, 4, 6, 8, 12, 16}) {
                detail::set_max_threads(t);
                const double ms = best_ms(3, [&] { auto p = preprocess_image(img); });
                std::printf(" %d: %.1f ms%s", t, ms, t < 16 ? "," : "\n");
            }
            detail::set_max_threads(8);
        }
        const auto jpeg = make_jpeg(w, h);
        if (!jpeg.empty()) {
            const double dec = best_ms(3, [&] { auto d = decode_image(jpeg); });
            auto d = decode_image(jpeg);
            const double both = best_ms(3, [&] {
                auto i = decode_image(jpeg);
                if (i) auto p = preprocess_image(*i, server);
            });
            const double probe = best_ms(3, [&] { auto s = probe_image(jpeg); });
            expect(bool(d), "decoding the %dx%d JPEG", w, h);
            std::printf("  decode %dx%d JPEG (%zu KB, stb_image): %.1f ms; decode + preprocess (max_pixels %lld): "
                        "%.1f ms; probe_image %.3f ms\n",
                        w, h, jpeg.size() / 1024, dec, (long long)server.max_pixels, both, probe);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* names[6] = {"base64", "decode", "rules", "patches", "video", "speed"};
    bool sections[6] = {};
    bool any = false;
    for (int a = 1; a < argc; ++a)
        for (int s = 0; s < 6; ++s)
            if (std::strcmp(argv[a], names[s]) == 0) sections[s] = any = true;
    if (!any)
        for (bool& s : sections) s = true;
    const double t0 = now_s();
    if (!load_golden()) {
        std::printf("FAIL cannot read %sgolden.bin (run tools/media/media_ref.py)\n", kDir.c_str());
        return 1;
    }
    std::printf("golden data: %zu arrays from %s\n", g_golden.size(), kDir.c_str());
    if (sections[0]) test_base64();
    if (sections[1]) test_decode();
    if (sections[2]) test_rules();
    if (sections[3]) test_patches();
    if (sections[4]) test_video();
    if (sections[5]) test_speed();
    std::printf("%lld checks, %lld failed, %.1f s\n", g_checks, g_fails, now_s() - t0);
    std::printf("%s\n", g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}
