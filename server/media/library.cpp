// library.cpp - media.h: the files of a request (File), what is remembered about files seen before (Memory), and the walk
// over the messages (Library::attach).
#include <algorithm>
#include <list>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

#include "sdk/json/builder.h"
#include "server/media/content_hash.h"
#include "server/media/ffmpeg.h"
#include "server/media/inline.h"
#include "server/media/media.h"
#include "server/media/parts.h"
#include "server/media/picture.h"
#include "server/media/program.h"
#include "server/media/tool_pictures.h"
#include "server/media/tree.h"
#include "server/media/video.h"

namespace nibbler::media {

namespace {

// What probing tells about a file.
struct Shape {
    int32_t width = 0, height = 0;
    int64_t frames = 1;
    double fps = 0;
};

class File final : public Media {
public:
    // `temp`: the video's temporary file when there is one already, else null.
    File(MediaKind kind_, uint64_t content_, const Shape& shape, std::string name, FetchedBytes bytes,
         std::unique_ptr<TempFile> temp, const DecodeLimits& limits)
        : name_(std::move(name)), bytes_(std::move(bytes)), limits_(limits), temp_(std::move(temp)) {
        kind = kind_;
        content = content_;
        width = shape.width;
        height = shape.height;
        frames = shape.frames;
        fps = shape.fps;
    }

    Result<> read(std::span<const int64_t> numbers,
                  const std::function<void(std::span<const uint8_t>)>& frame) const override {
        if (kind == MediaKind::picture) {
            if (auto r = read_picture(numbers, frame); !r) return fail_with(name_ + ": the picture could not be decoded", r.error());
        } else {
            if (auto r = read_video(numbers, frame); !r) return fail_with(name_ + ": the video could not be decoded", r.error());
        }
        return {};
    }

private:
    Result<> read_picture(std::span<const int64_t> numbers,
                          const std::function<void(std::span<const uint8_t>)>& frame) const {
        if (std::any_of(numbers.begin(), numbers.end(), [](int64_t n) { return n != 0; }))
            return fail(Fault::broken, "a picture has only frame 0");
        if (numbers.empty()) return {};
        const auto image = decode_image(*bytes_, limits_);
        if (!image) return std::unexpected(image.error());
        if (image->width != width || image->height != height)
            return fail("it has {}x{} pixels, its header promises {}x{}", image->width, image->height, width, height);
        for (size_t i = 0; i < numbers.size(); ++i) frame(image->rgb);
        return {};
    }

    Result<> read_video(std::span<const int64_t> numbers,
                        const std::function<void(std::span<const uint8_t>)>& frame) const {
        std::string path;
        {
            std::lock_guard lock(mu_);
            if (!temp_) {
                auto temp = std::make_unique<TempFile>();
                NIBBLER_TRY(temp->write(*bytes_));
                temp_ = std::move(temp);
            }
            path = temp_->path();
        }
        return read_frames(path, {width, height, frames, fps}, numbers, limits_, frame);
    }

    std::string name_;   // "image 1 of the request"
    FetchedBytes bytes_;
    DecodeLimits limits_;
    mutable std::mutex mu_;
    mutable std::unique_ptr<TempFile> temp_;   // for ffmpeg, which wants a file to seek in; stays as long as this does
};

// The shapes of the files seen last, by content and kind. A client sends its whole history with every request: known files
// then cost a hash, not an ffprobe run each. Any thread.
class Memory {
public:
    std::optional<Shape> find(uint64_t content, MediaKind kind) {
        std::lock_guard lock(mu_);
        const auto at = index_.find(key(content, kind));
        if (at == index_.end()) return std::nullopt;
        order_.splice(order_.begin(), order_, at->second);
        return at->second->second;
    }
    void put(uint64_t content, MediaKind kind, const Shape& shape) {
        std::lock_guard lock(mu_);
        const uint64_t k = key(content, kind);
        if (index_.contains(k)) return;
        order_.emplace_front(k, shape);
        index_[k] = order_.begin();
        if (order_.size() <= kMost) return;
        index_.erase(order_.back().first);
        order_.pop_back();
    }

private:
    static constexpr size_t kMost = 1024;
    static uint64_t key(uint64_t content, MediaKind kind) {
        return content ^ (kind == MediaKind::video ? 0x9E3779B97F4A7C15ull : 0);
    }
    std::mutex mu_;
    std::list<std::pair<uint64_t, Shape>> order_;   // the last used first
    std::unordered_map<uint64_t, std::list<std::pair<uint64_t, Shape>>::iterator> index_;
};

const char* const kNoFfmpeg =
#ifdef _WIN32
    "videos are not served: ffmpeg.exe and ffprobe.exe are not on this server's PATH";
#else
    "videos are not served: ffmpeg and ffprobe are not on this server's PATH";
#endif

}  // namespace

struct Library::Impl {
    Config config;
    std::unique_ptr<UrlFetcher> fetcher;   // null without Config::fetch
    Memory memory;
    mutable std::mutex stats_mu;
    Stats counts;

    // What is downloaded while one request is attached, by its URL: a tool result's picture is checked first and read
    // later, and even without room in the fetcher's cache it is downloaded once.
    using Downloads = std::unordered_map<std::string, FetchedBytes>;

    Result<FetchedBytes> download(std::string_view url, Downloads& have) const {
        const std::string key(url);
        if (const auto at = have.find(key); at != have.end()) return at->second;
        auto bytes = fetcher->get(url);
        if (bytes) have.emplace(key, *bytes);
        return bytes;
    }

    // Empty when the picture at `url` can be shown, else why not.
    std::string check_picture(std::string_view url, Downloads& have) {
        const auto bytes = download(url, have);
        if (!bytes) return bytes.error().message;
        const uint64_t content = content_hash(**bytes);
        if (memory.find(content, MediaKind::picture)) return {};
        const auto size = probe_image(**bytes, config.decode);
        if (!size) return "the answer is not a picture this server reads (" + size.error().message + ")";
        memory.put(content, MediaKind::picture, {size->width, size->height});
        return {};
    }

    // The bytes of one part, or a refusal that says what is accepted.
    Result<FetchedBytes> bytes_of(const json::Value& part, Downloads& have) const {
        const std::string_view accepted =
            fetcher ? "send it inline as a data: URL (data:image/png;base64,...), as a base64 source or as an http(s) URL"
                    : "send it inline as a data: URL (data:image/png;base64,...) or as a base64 source";
        const Source source = find_source(part);
        FetchedBytes out;
        switch (source.kind) {
            case SourceKind::kDataUrl: {
                auto url = parse_data_url(source.text);
                if (!url) return fail_with("the data: URL could not be read", url.error());
                out = std::make_shared<const std::vector<uint8_t>>(std::move(url->bytes));
                break;
            }
            case SourceKind::kBase64: {
                auto bytes = decode_base64(source.text);
                if (!bytes) return fail_with("the base64 data could not be read", bytes.error());
                out = std::make_shared<const std::vector<uint8_t>>(std::move(*bytes));
                break;
            }
            case SourceKind::kRemote: {
                if (!fetcher)
                    return fail("remote URLs (http, https) are not fetched by this server (it was started with "
                                "--no-image-fetch); {}", accepted);
                auto bytes = download(source.text, have);
                if (!bytes) return fail_with("the URL could not be fetched", bytes.error());
                out = std::move(*bytes);
                break;
            }
            case SourceKind::kLocal: return fail("local files are not read by this server; {}", accepted);
            case SourceKind::kFileId: return fail("file ids need stored files, and this server keeps none; {}", accepted);
            case SourceKind::kOther: {
                std::string text(source.text);
                const bool cut = cut_chars(text, 24);
                return fail("only {} are accepted, not '{}{}'; {}",
                            fetcher ? "data: URLs, http(s) URLs and base64 sources" : "data: URLs and base64 sources", text,
                            cut ? "..." : "", accepted);
            }
            case SourceKind::kNone: return fail("no picture or video data found in the part; {}", accepted);
        }
        if (out->empty()) return fail("the data is empty");
        return out;
    }

    // The file of one part. `known` is set when it was seen before.
    Result<std::unique_ptr<const Media>> open(const json::Value& part, MediaKind kind, std::string name, Downloads& have,
                                              bool& known) {
        auto bytes = bytes_of(part, have);
        if (!bytes) return std::unexpected(std::move(bytes.error()));
        const uint64_t content = content_hash(**bytes);
        std::unique_ptr<TempFile> temp;
        auto shape = memory.find(content, kind);
        known = shape.has_value();
        if (!known && kind == MediaKind::picture) {
            const auto size = probe_image(**bytes, config.decode);
            if (!size) return fail_with("the picture could not be read", size.error());
            shape = Shape{size->width, size->height};
        } else if (!known) {
            temp = std::make_unique<TempFile>();
            if (auto r = temp->write(**bytes); !r) return fail_with("the video could not be read", r.error());
            const auto info = probe_video(temp->path(), config.decode);
            if (!info) return fail_with("the video could not be read", info.error());
            shape = Shape{info->width, info->height, info->frames, info->fps};
        }
        if (!known) memory.put(content, kind, *shape);
        return std::make_unique<const File>(kind, content, *shape, std::move(name), std::move(*bytes), std::move(temp),
                                            config.decode);
    }
};

Library::Library(Config config) : impl_(std::make_unique<Impl>()) {
    if (config.fetch) {
        FetchConfig fetch;
        fetch.limits = config.limits;
        fetch.allow_private = config.fetch_private;
        fetch.log = config.log;
        fetch.tests = config.tests;
        impl_->fetcher = std::make_unique<UrlFetcher>(std::move(fetch));
    }
    impl_->config = std::move(config);
}

Library::~Library() = default;

Result<Attached> Library::attach(const json::Value& chat_request, bool pictures, bool videos) {
    Impl& m = *impl_;
    const double start = mono_ms();
    Impl::Downloads have;
    Attached out;
    out.request = chat_request;

    if (pictures && m.fetcher) {
        ToolPictures found;
        out.request = attach_tool_pictures(
            chat_request, [&](std::string_view url) { return m.check_picture(url, have); }, out.store, found);
        if (found.attached + found.failed > 0) {
            out.changed = true;
            std::lock_guard lock(m.stats_mu);
            m.counts.tool_pictures += found.attached;
            m.counts.tool_picture_failures += found.failed;
        }
    }

    uint64_t n_pictures = 0, n_videos = 0, n_known = 0;
    // The part that takes the place of `part`, a picture or a video of this kind.
    const auto replace = [&](const json::Value& part, MediaKind kind) -> Result<json::Value> {
        const bool picture = kind == MediaKind::picture;
        const std::string name = picture ? "image " + std::to_string(++n_pictures) + " of the request"
                                         : "video " + std::to_string(++n_videos) + " of the request";
        if (picture && !pictures) return fail("{}: this model does not read pictures", name);
        if (!picture && !videos) return fail("{}: this model does not read videos", name);
        if (!picture && (!m.config.decode.ffmpeg || !ffmpeg_available())) return fail("{}: {}", name, kNoFfmpeg);
        bool known = false;
        auto file = m.open(part, kind, name, have, known);
        if (!file) return fail_with(name, file.error());
        n_known += known;
        const std::string_view url = keep(out.store, "media:" + std::to_string(out.media.size()));
        out.media.push_back(file->get());
        out.files.push_back(std::move(*file));
        return url_part(out.store, picture ? "image_url" : "video_url", url);
    };

    const json::Value root = out.request;
    const std::span<const json::Value> messages = root["messages"].items();
    std::vector<json::Value> new_messages, parts;   // empty until something changes
    for (size_t i = 0; i < messages.size(); ++i) {
        const json::Value& content = messages[i]["content"];
        json::Value new_content;
        if (content.is_object()) {   // one part without a list around it
            const auto kind = media_kind(content);
            if (!kind) continue;
            auto part = replace(content, *kind);
            if (!part) return std::unexpected(std::move(part.error()));
            new_content = *part;
        } else {
            parts.clear();
            for (size_t k = 0; k < content.items().size(); ++k) {
                const json::Value& item = content.items()[k];
                const auto kind = media_kind(item);
                if (!kind) continue;
                auto part = replace(item, *kind);
                if (!part) return std::unexpected(std::move(part.error()));
                if (parts.empty()) parts.assign(content.items().begin(), content.items().end());
                parts[k] = *part;
            }
            if (parts.empty()) continue;
            new_content = array_of(out.store, parts);
        }
        if (new_messages.empty()) new_messages.assign(messages.begin(), messages.end());
        new_messages[i] = with_member(out.store, messages[i], "content", new_content);
    }
    if (out.media.empty()) return out;
    out.request = with_member(out.store, root, "messages", array_of(out.store, new_messages));
    out.changed = true;

    std::lock_guard lock(m.stats_mu);
    ++m.counts.requests;
    m.counts.pictures += n_pictures;
    m.counts.videos += n_videos;
    m.counts.known += n_known;
    m.counts.attach_ms += mono_ms() - start;
    return out;
}

Stats Library::stats() const {
    Stats s;
    {
        std::lock_guard lock(impl_->stats_mu);
        s = impl_->counts;
    }
    s.fetch = impl_->fetcher != nullptr;
    if (impl_->fetcher) s.fetched = impl_->fetcher->stats();
    return s;
}

std::string Attached::text() const {
    std::string out;
    json::Builder(out).value(request);
    return out;
}

}  // namespace nibbler::media
