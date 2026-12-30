// fetcher.h - pictures and videos by http(s) URL: a GET with limits on size and time, and what came kept by the exact
// URL, so that a client that sends its whole history again gets the same bytes, and so the same prompt, without a new
// download. Connections go to public addresses only (guard.h).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/result.h"
#include "server/media/limits.h"

namespace nibbler::media {

struct FetchConfig {
    FetchLimits limits;
    // Connect to any address. Without it a URL, or a redirect, that leads to a loopback, private, link-local or other
    // address that is not public is refused before its request.
    bool allow_private = false;
    // Gets one line for each refusal, with the address behind it: the client is told only that it is not public, for what
    // a name means inside this network is not the client's to learn. Any thread. Empty: standard error.
    std::function<void(std::string_view)> log;

    // How tests stand in for the internet; the server leaves all of it empty.
    struct Tests {
        // "name=address[,address]": what these names resolve to. "name=" does not resolve, "name=timeout" is a lookup
        // that does not answer in time.
        std::vector<std::string> hosts;
        // In place of this machine's networks: "address/bits", "route address/bits", or "unavailable" for a system that
        // gives no list.
        std::vector<std::string> local;
        std::string public_addresses;   // these, with commas between them, count as public
        std::string pin;                // the address a request is held to in place of the checked one
        std::string proxy;              // "host:port", in place of the system's proxy
    } tests;
};

// What was downloaded. Shared, so the cache can let go of it while a request still uses it.
using FetchedBytes = std::shared_ptr<const std::vector<uint8_t>>;

struct FetchStats {
    uint64_t downloads = 0, failures = 0, bytes_downloaded = 0;   // failures: of the downloads
    uint64_t hits = 0, entries = 0, bytes_cached = 0, evictions = 0;
    uint64_t failure_hits = 0, failures_kept = 0;   // errors given again without a download; failures kept now
    double download_ms = 0;
};

class UrlFetcher {
public:
    explicit UrlFetcher(FetchConfig config);
    ~UrlFetcher();
    UrlFetcher(const UrlFetcher&) = delete;
    UrlFetcher& operator=(const UrlFetcher&) = delete;

    // The body at `url` (http or https), from the cache or downloaded and then kept; or a sentence for the client, kept
    // for FetchLimits::failure_ms. Any thread, several at once: nothing is locked during a download, and when two
    // download the same URL at once, both get the body that was kept first.
    Result<FetchedBytes> get(std::string_view url);

    FetchStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nibbler::media
