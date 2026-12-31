// tool_pictures.h - pictures that reached the server as text in a tool result. A client's own fetch tool downloads a link
// and reads the body as UTF-8, so a picture arrives as replacement characters nobody can use. Such a result keeps its head
// lines, its body becomes a note of one line, and the picture follows the message as an image part with its URL, which is
// then fetched like any other picture's.
#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/json/json.h"
#include "server/base/base.h"

namespace nibbler::media {

// What the server makes of a picture's URL: empty when it can show the picture, else why not (a sentence).
using PictureCheck = std::function<std::string(std::string_view url)>;

struct ToolPictures {
    size_t attached = 0;   // follow their result as image parts
    size_t failed = 0;     // refused by the check: the note says why
};

// Rewrites the text of one tool result. A picture in it is a line "URL: http(s)://...", then a line "Content-Type:
// image/<x>" (not image/svg+xml: that is text, readable as it is), maybe more head lines, then a line "--- Content ---" or
// an empty one, and the body, which becomes a note in brackets. The text is either JSON as the AI SDK sends a tool's output
// ([{"query": url, "result": text}, ...]; each result is edited inside its JSON string, the rest stays byte for byte) or
// plain text with one or more results (a body ends where the next URL and Content-Type lines begin). Pictures count from
// `first_number`; the URLs of those `check` accepts are added to `urls`. False, with `out` untouched: no picture in it.
bool rewrite_tool_text(std::string_view text, const PictureCheck& check, size_t first_number, std::string& out,
                       std::vector<std::string>& urls, ToolPictures& count);

// The chat request `root` with every message of the role "tool" rewritten so: its text (a string, or each text part), and
// one image_url part for each accepted picture after the message's last part. `root` itself when there is no picture;
// otherwise a copy whose new parts live in `store`. The same request and the same answers of `check` give the same tree.
json::Value attach_tool_pictures(const json::Value& root, const PictureCheck& check, JsonStore& store, ToolPictures& count);

}  // namespace nibbler::media
