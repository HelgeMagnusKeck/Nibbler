// ffmpeg.cpp - the parts pictures and videos share (ffmpeg.h).
#include "server/media/ffmpeg.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>

#include "server/media/program.h"
#include "server/media/text.h"

namespace nibbler::media {

const std::string& ffmpeg_exe() {
    static const std::string path = find_program("ffmpeg");
    return path;
}

const std::string& ffprobe_exe() {
    static const std::string path = find_program("ffprobe");
    return path;
}

bool ffmpeg_available() { return !ffmpeg_exe().empty() && !ffprobe_exe().empty(); }

void add_input(std::vector<std::string>& args, const std::string& path) {
    args.insert(args.end(), {"-protocol_whitelist", "file", "-i", "file:" + path});
}

void each_line(std::string_view text, const std::function<void(std::string_view line)>& line) {
    while (!text.empty()) {
        const size_t end = std::min(text.find('\n'), text.size());
        std::string_view one = text.substr(0, end);
        if (!one.empty() && one.back() == '\r') one.remove_suffix(1);
        line(one);
        text.remove_prefix(std::min(end + 1, text.size()));
    }
}

void FrameSize::field(std::string_view key, std::string_view value) noexcept {
    if (key.ends_with("rotation")) {
        std::from_chars(value.data(), value.data() + value.size(), rotation_);
        return;
    }
    int64_t v = 0;
    if (std::from_chars(value.data(), value.data() + value.size(), v).ec != std::errc() || v < 0 || v > INT32_MAX) return;
    // ffprobe gives the stream's fields before those of its side data
    if (key == "width") wide_ = v;
    else if (key == "height") high_ = v;
    else if (key.ends_with("crop_left") || key.ends_with("crop_right")) wide_ -= v;
    else if (key.ends_with("crop_top") || key.ends_with("crop_bottom")) high_ -= v;
}

bool FrameSize::sideways() const noexcept {
    const double half_turns = std::fabs(std::fmod(rotation_, 180.0));
    return std::fabs(half_turns - 90) < 1;   // ffmpeg's own tolerance
}

std::string because(std::string_view errors, std::string_view path) {
    std::string line(last_line(errors));
    const std::string file = "file:" + std::string(path);
    for (const std::string& name : {file + ": ", file, std::string(path)})
        for (size_t at; !name.empty() && (at = line.find(name)) != std::string::npos;)
            line.replace(at, name.size(), name.ends_with(": ") ? "" : "the file");
    // "[mov,mp4 @ 0000021F5A3C0040] ...": the address of an object of ffmpeg's
    for (size_t at = 0; (at = line.find(" @ ", at)) != std::string::npos;) {
        size_t end = at + 3;
        while (end < line.size() && std::isxdigit(static_cast<unsigned char>(line[end]))) ++end;
        if (end > at + 3 && end < line.size() && line[end] == ']') line.erase(at, end - at);
        else ++at;
    }
    return line.empty() ? std::string() : ": " + line;
}

namespace {

bool header_done(std::string_view h) {
    if (h.size() < 2) return false;
    if (h[1] == '7') return h.ends_with("ENDHDR\n");
    // P6: four words, and the last one has just ended
    if (!blank(h.back()) || blank(h[h.size() - 2])) return false;
    int words = 0;
    for (size_t i = 0; i + 1 < h.size(); ++i)
        if (!blank(h[i]) && blank(h[i + 1])) ++words;
    return words == 4;
}

int32_t to_int(std::string_view s) {
    int32_t v = -1;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc() && r.ptr == s.data() + s.size() ? v : -1;
}

}  // namespace

// "P6\n<w> <h>\n255\n", or "P7\nWIDTH <w>\nHEIGHT <h>\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n".
bool NetpbmReader::parse_header() {
    std::vector<std::string_view> words;
    for (std::string_view h = header_; !(h = trim(h)).empty();) {
        size_t n = 0;
        while (n < h.size() && !blank(h[n])) ++n;
        words.push_back(h.substr(0, n));
        h.remove_prefix(n);
    }
    int max_value = -1;
    width_ = height_ = -1;
    channels_ = -1;
    if (words.size() == 4 && words[0] == "P6") {
        width_ = to_int(words[1]);
        height_ = to_int(words[2]);
        max_value = to_int(words[3]);
        channels_ = 3;
    } else if (!words.empty() && words[0] == "P7") {
        for (size_t i = 1; i + 1 < words.size(); ++i) {
            if (words[i] == "WIDTH") width_ = to_int(words[i + 1]);
            else if (words[i] == "HEIGHT") height_ = to_int(words[i + 1]);
            else if (words[i] == "DEPTH") channels_ = to_int(words[i + 1]);
            else if (words[i] == "MAXVAL") max_value = to_int(words[i + 1]);
        }
    } else {
        error_ = "not a PPM/PAM frame header";
        return false;
    }
    if (width_ <= 0 || height_ <= 0 || max_value != 255 || (channels_ != 3 && channels_ != 4)) {
        error_ = "unexpected frame header '" + header_.substr(0, 64) + "'";
        return false;
    }
    if (static_cast<int64_t>(width_) * height_ > max_pixels_) {
        error_ = std::format("frame of {}x{} pixels is above the limit", width_, height_);
        return false;
    }
    return true;
}

bool NetpbmReader::feed(std::span<const uint8_t> bytes) {
    if (!error_.empty()) return false;
    while (!bytes.empty()) {
        if (need_ == 0) {
            header_.push_back(static_cast<char>(bytes[0]));
            bytes = bytes.subspan(1);
            if (header_.size() > 256) {
                error_ = "frame header too long";
                return false;
            }
            if (header_done(header_)) {
                if (!parse_header()) return false;
                header_.clear();
                need_ = static_cast<size_t>(width_) * static_cast<size_t>(height_) * static_cast<size_t>(channels_);
                pixels_.resize(need_);
                filled_ = 0;
            }
            continue;
        }
        const size_t take = std::min(need_ - filled_, bytes.size());
        std::memcpy(pixels_.data() + filled_, bytes.data(), take);
        filled_ += take;
        bytes = bytes.subspan(take);
        if (filled_ < need_) continue;
        need_ = 0;
        std::swap(pixels_, last_);
        if (auto r = sink_(width_, height_, channels_, last_); !r) {
            error_ = std::move(r.error().message);
            return false;
        }
    }
    return true;
}

}  // namespace nibbler::media
