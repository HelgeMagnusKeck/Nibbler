// download.h - one download, without the cache: the system's own HTTP client under the fetcher's limits, redirect rules
// and address rules. download_windows.cpp uses WinHTTP, download_linux.cpp libcurl; both refuse the same things with the
// same sentences.
#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "sdk/api/result.h"
#include "server/media/fetch/fetcher.h"
#include "server/media/fetch/guard.h"

namespace nibbler::media {

// The HTTP client, opened once: its proxy settings, certificates and idle connections serve every download.
class Downloader {
public:
    static Result<std::unique_ptr<Downloader>> open(const FetchConfig& config);
    virtual ~Downloader() = default;

    // The body at `url`, or a sentence for the client. `transient` is set when that sentence may not hold for long (a
    // name lookup that did not answer in time), so it must not be kept as the URL's answer. Any thread, several at once.
    virtual Result<std::vector<uint8_t>> get(std::string_view url, bool& transient) = 0;
};

// What both systems refuse before they open a connection: another scheme, an overlong URL, control characters.
Result<> check_url(std::string_view url);
// Longer URLs are refused, also as a redirect's target.
inline constexpr size_t kMaxUrl = 8192;
// The refusals both sides word alike.
std::string mebibytes(uint64_t bytes);                         // "20 MiB"
std::string took_too_long(const FetchLimits& limits);
std::string no_answer_in_time(const FetchLimits& limits);
std::string redirect_refused(const FetchLimits& limits);
bool is_redirect(long status);
bool has_control_characters(std::string_view url);

}  // namespace nibbler::media
