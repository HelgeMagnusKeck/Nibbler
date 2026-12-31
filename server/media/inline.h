// inline.h - pictures and videos that travel inside a request: base64 text and data: URLs, read, and shortened for
// whoever keeps a request to look at. Pure functions, any thread.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/result.h"
#include "sdk/json/json.h"
#include "server/base/base.h"

namespace nibbler::media {

// Base64 (RFC 4648) in the standard or the URL-safe alphabet, with or without its '=' at the end. White space is
// skipped: some clients break the lines.
Result<std::vector<uint8_t>> decode_base64(std::string_view text);

struct DataUrl {
    std::string mime;   // in lower case, without parameters: "image/png"; empty when the URL names none
    std::vector<uint8_t> bytes;
};
// data:[<mime>][;name=value]*[;base64],<data>. Data that is not base64 is percent-decoded.
Result<DataUrl> parse_data_url(std::string_view url);

// `value` with a short note in place of each data: URL and base64 source of 512 characters or more, so that a kept
// request holds the conversation and not the pictures. `value` itself when there is none; otherwise a copy whose new
// parts live in `store`, and whose other parts are still those of `value`.
json::Value elide_media(const json::Value& value, JsonStore& store);

}  // namespace nibbler::media
