// download.cpp - the checks and sentences both downloads share (download.h).
#include "server/media/fetch/download.h"

#include <algorithm>
#include <format>

#include "server/media/text.h"

namespace nibbler::media {

Result<> check_url(std::string_view url) {
    if (!starts_with_ci(url, "http://") && !starts_with_ci(url, "https://")) return fail("only http and https URLs are fetched");
    if (url.size() > kMaxUrl) return fail("the URL is longer than 8,192 characters");
    if (has_control_characters(url)) return fail("the URL holds control characters");
    return {};
}

bool has_control_characters(std::string_view url) {
    return std::any_of(url.begin(), url.end(), [](char c) { return static_cast<unsigned char>(c) < 0x20 || c == 0x7F; });
}

bool is_redirect(long status) {
    return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
}

std::string mebibytes(uint64_t bytes) { return std::to_string((bytes + (1u << 20) - 1) >> 20) + " MiB"; }

std::string took_too_long(const FetchLimits& limits) {
    return std::format("the download took longer than {} s", (limits.total_ms + 999) / 1000);
}

std::string no_answer_in_time(const FetchLimits& limits) {
    return std::format("the server did not answer in time ({} s per wait)", (limits.phase_ms + 999) / 1000);
}

std::string redirect_refused(const FetchLimits& limits) {
    return std::format("a redirect was refused (from https to http, or more than {})", limits.max_redirects);
}

}  // namespace nibbler::media
