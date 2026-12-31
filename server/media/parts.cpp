// parts.cpp - parts.h.
#include "server/media/parts.h"

#include "server/media/text.h"

namespace nibbler::media {

namespace {

Source classify(std::string_view url) {
    url = trim(url);
    if (starts_with_ci(url, "data:")) return {SourceKind::kDataUrl, url};
    if (starts_with_ci(url, "http://") || starts_with_ci(url, "https://")) return {SourceKind::kRemote, url};
    const bool drive = url.size() > 2 && url[1] == ':' && (url[2] == '\\' || url[2] == '/');
    if (drive || starts_with_ci(url, "file:") || url.starts_with('/') || url.starts_with('\\') || url.starts_with('.'))
        return {SourceKind::kLocal, url};
    return {SourceKind::kOther, url};
}

}  // namespace

std::optional<MediaKind> media_kind(const json::Value& part) {
    const std::string_view type = part["type"].as_string();
    if (type == "image_url" || type == "input_image" || type == "image") return MediaKind::picture;
    if (type == "video_url" || type == "input_video" || type == "video") return MediaKind::video;
    return std::nullopt;
}

Source find_source(const json::Value& part) {
    const std::string_view type = part["type"].as_string();
    for (const std::string_view key : {type, std::string_view("image_url"), std::string_view("video_url"),
                                       std::string_view("url"), std::string_view("image"), std::string_view("video")}) {
        const json::Value& v = part[key];
        const std::string_view url = v.is_string() ? v.as_string() : v["url"].as_string();
        if (!key.empty() && !url.empty()) return classify(url);
    }
    for (const json::Value* source : {&part["source"], &part[type]["source"]}) {
        const std::string_view kind = (*source)["type"].as_string();
        if (kind == "base64") return {SourceKind::kBase64, (*source)["data"].as_string()};
        if (kind == "url") return classify((*source)["url"].as_string());
        if (kind == "file") return {SourceKind::kFileId, {}};
    }
    if (part["file_id"].is_string() || part[type]["file_id"].is_string()) return {SourceKind::kFileId, {}};
    return {};
}

}  // namespace nibbler::media
