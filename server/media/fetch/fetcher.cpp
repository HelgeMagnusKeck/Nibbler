// fetcher.cpp - what UrlFetcher (fetcher.h) keeps: bodies by their URL in one list, the newest first, and failed URLs
// with their error and its end in another, each with a map into it. One short lock around each lookup and each insert.
#include "server/media/fetch/fetcher.h"

#include <chrono>
#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "server/base/base.h"
#include "server/media/fetch/download.h"

namespace nibbler::media {

using Clock = std::chrono::steady_clock;

struct UrlFetcher::Impl {
    FetchConfig config;
    std::once_flag opened;   // by the first download: a server nobody sends a URL opens no HTTP client
    Result<std::unique_ptr<Downloader>> http = fail("not opened");

    struct Body {
        std::string url;
        FetchedBytes bytes;
    };
    struct Failure {
        std::string url;
        Error error;
        Clock::time_point until;
    };
    mutable std::mutex mu;
    std::list<Body> bodies;
    std::unordered_map<std::string_view, std::list<Body>::iterator> by_url;            // keys view into bodies
    std::list<Failure> failures;
    std::unordered_map<std::string_view, std::list<Failure>::iterator> failure_by_url;   // keys view into failures
    FetchStats stats;

    // The callers of these three hold the lock.
    void forget_failure(std::list<Failure>::iterator it) {
        failure_by_url.erase(it->url);
        failures.erase(it);
    }
    void keep_failure(std::string_view url, const Error& error) {
        const FetchLimits& limits = config.limits;
        if (limits.failure_ms == 0 || limits.failures_kept == 0) return;
        if (const auto it = failure_by_url.find(url); it != failure_by_url.end()) forget_failure(it->second);
        while (failures.size() >= limits.failures_kept) forget_failure(std::prev(failures.end()));
        failures.push_front({std::string(url), error, Clock::now() + std::chrono::milliseconds(limits.failure_ms)});
        failure_by_url.emplace(failures.front().url, failures.begin());
    }
    // Keeps `bytes` and gives what is kept: `bytes`, or the body another request kept first.
    FetchedBytes keep(std::string_view url, FetchedBytes bytes) {
        if (const auto it = by_url.find(url); it != by_url.end()) {
            bodies.splice(bodies.begin(), bodies, it->second);
            return it->second->bytes;
        }
        const uint64_t size = bytes->size(), room = config.limits.cache_bytes;
        if (size > room) return bytes;   // used once, not kept
        while (!bodies.empty() && stats.bytes_cached + size > room) {
            stats.bytes_cached -= bodies.back().bytes->size();
            by_url.erase(bodies.back().url);
            bodies.pop_back();
            ++stats.evictions;
        }
        bodies.push_front({std::string(url), bytes});
        by_url.emplace(bodies.front().url, bodies.begin());
        stats.bytes_cached += size;
        return bytes;
    }
};

UrlFetcher::UrlFetcher(FetchConfig config) : impl_(std::make_unique<Impl>()) { impl_->config = std::move(config); }
UrlFetcher::~UrlFetcher() = default;

Result<FetchedBytes> UrlFetcher::get(std::string_view url) {
    Impl& m = *impl_;
    {
        std::lock_guard lock(m.mu);
        if (const auto it = m.by_url.find(url); it != m.by_url.end()) {
            m.bodies.splice(m.bodies.begin(), m.bodies, it->second);
            ++m.stats.hits;
            return it->second->bytes;
        }
        if (const auto it = m.failure_by_url.find(url); it != m.failure_by_url.end()) {
            if (Clock::now() < it->second->until) {
                ++m.stats.failure_hits;
                return std::unexpected(it->second->error);
            }
            m.forget_failure(it->second);
        }
    }
    std::call_once(m.opened, [&] { m.http = Downloader::open(m.config); });
    if (!m.http) return std::unexpected(m.http.error());

    const double start = mono_ms();
    bool transient = false;
    Result<std::vector<uint8_t>> body = (*m.http)->get(url, transient);
    const double took = mono_ms() - start;

    std::lock_guard lock(m.mu);
    ++m.stats.downloads;
    m.stats.download_ms += took;
    if (!body) {
        ++m.stats.failures;
        if (!transient) m.keep_failure(url, body.error());
        return std::unexpected(std::move(body.error()));
    }
    m.stats.bytes_downloaded += body->size();
    return m.keep(url, std::make_shared<const std::vector<uint8_t>>(std::move(*body)));
}

FetchStats UrlFetcher::stats() const {
    std::lock_guard lock(impl_->mu);
    FetchStats s = impl_->stats;
    s.entries = impl_->bodies.size();
    s.failures_kept = impl_->failures.size();
    return s;
}

}  // namespace nibbler::media
