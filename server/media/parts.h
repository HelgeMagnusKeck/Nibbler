// parts.h - which content parts of a chat request are pictures and videos, and where each keeps its bytes, in every
// shape clients send: OpenAI's chat and Responses APIs, Anthropic's, and the bare forms some clients use. Pure functions,
// any thread.
#pragma once

#include <optional>
#include <string_view>

#include "sdk/api/kernel.h"
#include "sdk/json/json.h"

namespace nibbler::media {

// What a content part is by its "type": image_url, input_image and image are pictures, video_url, input_video and video
// are videos. nullopt: anything else.
std::optional<MediaKind> media_kind(const json::Value& part);

enum class SourceKind { kNone, kDataUrl, kBase64, kRemote, kLocal, kFileId, kOther };

struct Source {
    SourceKind kind = SourceKind::kNone;
    std::string_view text;   // the URL without blanks around it, or the base64 data; points into the part
};

// The URL (a string, or an object with "url") under the part's own type or one of the usual keys; else a "source"
// {"type": "base64" | "url" | "file"}; else a "file_id".
Source find_source(const json::Value& part);

}  // namespace nibbler::media
