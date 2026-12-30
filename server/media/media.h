// media.h - the pictures and videos of a chat request, from whatever shape the client sent to what a kernel takes: each
// one becomes a nibbler::Media that keeps its bytes and decodes them on demand, and the request names it by its place in
// the list. How large a picture is shown and which frames of a video are looked at is the kernel's business; this side
// knows no model. README.md in this folder has the rules.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/kernel.h"
#include "sdk/api/result.h"
#include "sdk/json/json.h"
#include "server/base/base.h"
#include "server/media/fetch/fetcher.h"
#include "server/media/limits.h"

namespace nibbler::media {

struct Config {
    // Download http(s) URLs, also those of pictures a client's own fetch tool returned as text (tool_pictures.h). Off: a
    // URL is refused and tool results stay as they were sent.
    bool fetch = true;
    // From any address, private networks and this machine included. Off: from public addresses only.
    bool fetch_private = false;
    FetchLimits limits;
    DecodeLimits decode;
    // Gets a line for each refused address. Any thread. Empty: standard error.
    std::function<void(std::string_view)> log;
    FetchConfig::Tests tests;   // for tests of the fetcher only
};

// A request ready for a kernel. It owns the files and the parts of the tree that are new; the rest of the tree is still
// that of the client's document. Movable. Keep it, and the document, as long as the prompt made from it.
struct Attached {
    json::Value request;
    bool changed = false;                               // false: `request` is what came, and `media` is empty
    std::vector<const Media*> media;                    // for RenderOptions::media, the number N of "media:N" its index
    std::vector<std::unique_ptr<const Media>> files;    // owns them
    JsonStore store;

    std::string text() const;   // `request` as compact JSON
};

struct Stats {
    uint64_t requests = 0;                 // with a picture or a video in them
    uint64_t pictures = 0, videos = 0;     // in those requests
    uint64_t known = 0;                    // of these: seen before, so their header was not read again
    uint64_t tool_pictures = 0;            // found as text in a tool result and attached
    uint64_t tool_picture_failures = 0;    // found, but not shown: the result has a note
    double attach_ms = 0;                  // reading, fetching and probing, all requests together
    bool fetch = false;                    // Config::fetch
    FetchStats fetched;
};

// One for the server. Any thread, several requests at once.
class Library {
public:
    explicit Library(Config config);
    ~Library();
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;

    // Finds the pictures and videos in the messages of a chat request, gets their bytes, reads what each is from its
    // header, and puts {"type": "image_url", "image_url": {"url": "media:N"}} or {"type": "video_url", "video_url":
    // {"url": "media:N"}} in the place of each. N counts from 0 over both kinds, in the order of the messages.
    // `pictures` and `videos`: what the model reads; a part of the other kind is an error, and without pictures the tool
    // results stay as they are. A request without media is given back as it is, nothing copied.
    // Waits for downloads. The error names the picture or video by its place, "image 2 of the request: ...".
    Result<Attached> attach(const json::Value& chat_request, bool pictures, bool videos);

    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nibbler::media
