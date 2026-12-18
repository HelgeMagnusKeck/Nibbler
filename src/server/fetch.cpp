// fetch.cpp - UrlFetcher (fetch.h): WinHTTP in its synchronous mode on the request's own connection thread, one
// session for the server (opened on first use, so the system proxy is looked up once), the bodies by URL in one LRU
// list with a map into it, and failed URLs with their error and expiry in another; one short lock around each
// lookup and each insert, never around a download.
#include "src/server/fetch.h"

#ifdef _WIN32
#include <windows.h>
#include <winhttp.h>
#else
#include <curl/curl.h>
#endif

#include <algorithm>
#include <chrono>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace fp4::server {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        char c = s[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != prefix[i]) return false;
    }
    return true;
}

#ifdef _WIN32
std::wstring widen(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

#endif
std::string mib(uint64_t bytes) { return std::to_string((bytes + (1u << 20) - 1) >> 20) + " MiB"; }

#ifdef _WIN32
// WinHTTP's errors in words a client can act on.
std::string why(DWORD e, const FetchLimits& lim) {
    switch (e) {
        case ERROR_WINHTTP_TIMEOUT:
            return "the server did not answer in time (" + std::to_string((lim.phase_ms + 999) / 1000) + " s per wait)";
        case ERROR_WINHTTP_NAME_NOT_RESOLVED: return "the host name could not be resolved";
        case ERROR_WINHTTP_CANNOT_CONNECT: return "the connection could not be made";
        case ERROR_WINHTTP_CONNECTION_ERROR: return "the connection was reset";
        case ERROR_WINHTTP_SECURE_FAILURE:
        case ERROR_WINHTTP_SECURE_INVALID_CERT:
        case ERROR_WINHTTP_SECURE_CERT_DATE_INVALID:
        case ERROR_WINHTTP_SECURE_CERT_CN_INVALID:
        case ERROR_WINHTTP_SECURE_INVALID_CA:
        case ERROR_WINHTTP_SECURE_CERT_REVOKED:
        case ERROR_WINHTTP_SECURE_CHANNEL_ERROR: return "the TLS connection failed (certificate or protocol)";
        case ERROR_WINHTTP_REDIRECT_FAILED:
            return "a redirect was refused (from https to http, or more than " + std::to_string(lim.max_redirects) + ")";
        case ERROR_WINHTTP_INVALID_URL:
        case ERROR_WINHTTP_UNRECOGNIZED_SCHEME: return "the URL is not valid";
        case ERROR_WINHTTP_INVALID_SERVER_RESPONSE:
        case ERROR_WINHTTP_HEADER_NOT_FOUND: return "the answer was not valid HTTP";
        case ERROR_WINHTTP_AUTO_PROXY_SERVICE_ERROR:
        case ERROR_WINHTTP_UNABLE_TO_DOWNLOAD_SCRIPT:
        case ERROR_WINHTTP_BAD_AUTO_PROXY_SCRIPT: return "the system proxy settings could not be applied";
        default: return "WinHTTP error " + std::to_string(e);
    }
}

struct Handle {
    HINTERNET h = nullptr;
    explicit Handle(HINTERNET x) : h(x) {}
    ~Handle() {
        if (h) WinHttpCloseHandle(h);
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

Result<std::vector<uint8_t>> download(HINTERNET session, std::string_view url, const FetchLimits& lim) {
    const auto t0 = Clock::now();
    const auto too_long = [&] { return ms_since(t0) > lim.total_ms; };
    const auto too_long_error = [&] {
        return fail("the download took longer than {} s", (lim.total_ms + 999) / 1000);
    };
    if (!starts_with_ci(url, "http://") && !starts_with_ci(url, "https://")) return fail("only http and https URLs are fetched");
    if (url.size() > 8192) return fail("the URL is longer than 8,192 characters");
    for (const char c : url)
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) return fail("the URL holds control characters");
    std::wstring w = widen(url);
    if (const size_t hash = w.find(L'#'); hash != std::wstring::npos) w.resize(hash);   // a fragment is not sent
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof uc;
    uc.dwHostNameLength = uc.dwUrlPathLength = uc.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(w.c_str(), static_cast<DWORD>(w.size()), 0, &uc)) return fail("the URL is not valid");
    if (uc.nScheme != INTERNET_SCHEME_HTTP && uc.nScheme != INTERNET_SCHEME_HTTPS) return fail("only http and https URLs are fetched");
    if (uc.lpszHostName == nullptr || uc.dwHostNameLength == 0) return fail("the URL names no host");
    const std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring path;
    if (uc.lpszUrlPath) path.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.lpszExtraInfo) path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    if (path.empty() || path[0] != L'/') path.insert(path.begin(), L'/');

    const Handle conn(WinHttpConnect(session, host.c_str(), uc.nPort, 0));
    if (!conn.h) return fail("{}", why(GetLastError(), lim));
    const Handle req(WinHttpOpenRequest(conn.h, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                        WINHTTP_DEFAULT_ACCEPT_TYPES,
                                        uc.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0));
    if (!req.h) return fail("{}", why(GetLastError(), lim));
    // Every wait gets the phase limit or what is left of the total, whichever is less, so a server that sends a byte
    // now and then cannot stretch the download. WinHTTP fires its timeouts on a coarse timer (measured: a limit of
    // 0.5 to 2 s fires after 4 s, one of 6 s after 8 s), so a wait ends up to 4 s after its limit.
    const auto wait_ms = [&] {
        const double left = static_cast<double>(lim.total_ms) - ms_since(t0);
        return static_cast<int>(std::max(1.0, std::min(static_cast<double>(lim.phase_ms), left)));
    };
    const auto failed = [&] {   // after a WinHTTP call returned FALSE
        const DWORD e = GetLastError();
        if (e == ERROR_WINHTTP_TIMEOUT && too_long()) return too_long_error();
        return fail("{}", why(e, lim));
    };
    const int w0 = wait_ms();
    WinHttpSetTimeouts(req.h, w0, w0, w0, w0);
    DWORD v = static_cast<DWORD>(w0);   // the wait for the answer's head has an option of its own (90 s by default)
    WinHttpSetOption(req.h, WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT, &v, sizeof v);
    v = lim.max_redirects;
    WinHttpSetOption(req.h, WINHTTP_OPTION_MAX_HTTP_AUTOMATIC_REDIRECTS, &v, sizeof v);
    v = WINHTTP_DECOMPRESSION_FLAG_ALL;
    WinHttpSetOption(req.h, WINHTTP_OPTION_DECOMPRESSION, &v, sizeof v);

    if (!WinHttpSendRequest(req.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0)) return failed();
    if (too_long()) return too_long_error();
    v = static_cast<DWORD>(wait_ms());
    WinHttpSetOption(req.h, WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT, &v, sizeof v);
    if (!WinHttpReceiveResponse(req.h, nullptr)) return failed();
    if (too_long()) return too_long_error();
    DWORD status = 0, size = sizeof status;
    if (!WinHttpQueryHeaders(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                             &status, &size, WINHTTP_NO_HEADER_INDEX))
        return fail("the answer has no status");
    if (status < 200 || status > 299) return fail("the server answered HTTP {}", status);
    uint64_t declared = 0;
    size = sizeof declared;
    const bool has_length = WinHttpQueryHeaders(req.h, WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER64,
                                                WINHTTP_HEADER_NAME_BY_INDEX, &declared, &size, WINHTTP_NO_HEADER_INDEX);
    if (has_length && declared > lim.max_bytes)
        return fail("the answer has {} bytes, more than the {} this server fetches", declared, mib(lim.max_bytes));
    std::vector<uint8_t> body;
    if (has_length) body.reserve(static_cast<size_t>(declared));
    for (;;) {
        v = static_cast<DWORD>(wait_ms());
        WinHttpSetOption(req.h, WINHTTP_OPTION_RECEIVE_TIMEOUT, &v, sizeof v);
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(req.h, &avail)) return failed();
        if (avail == 0) break;
        const size_t at = body.size();
        if (at + avail > lim.max_bytes) return fail("the answer is larger than the {} this server fetches", mib(lim.max_bytes));
        body.resize(at + avail);
        DWORD got = 0;
        if (!WinHttpReadData(req.h, body.data() + at, avail, &got)) return failed();
        body.resize(at + got);
        if (too_long()) return too_long_error();
    }
    return body;
}

#else
// Linux: libcurl in its easy (synchronous) mode on the request's own thread, with the same limits and messages.
struct CurlBody {
    std::vector<uint8_t> body;
    uint64_t max_bytes = 0;
    bool too_large = false;
    Clock::time_point t0;
    uint32_t total_ms = 0;
    bool too_long = false;
    long status = 0;         // of the response whose fields come in (a redirect's, then the final one's)
    uint64_t declared = 0;   // a 2xx answer's Content-Length over max_bytes: refused before its body, as on Windows
};

size_t on_field(char* data, size_t, size_t n, void* user) {
    auto* b = static_cast<CurlBody*>(user);
    const std::string_view line(data, n);
    if (line.size() > 9 && line.substr(0, 5) == "HTTP/") {
        b->status = std::strtol(std::string(line.substr(line.find(' ') + 1, 3)).c_str(), nullptr, 10);
    } else if (b->status >= 200 && b->status <= 299 && starts_with_ci(line, "content-length:")) {
        const uint64_t v = std::strtoull(std::string(line.substr(15)).c_str(), nullptr, 10);
        if (v > b->max_bytes) {
            b->declared = v;
            return 0;   // stops the transfer
        }
    }
    return n;
}

size_t on_body(char* data, size_t, size_t n, void* user) {
    auto* b = static_cast<CurlBody*>(user);
    if (b->body.size() + n > b->max_bytes) {
        b->too_large = true;
        return 0;   // stops the transfer
    }
    b->body.insert(b->body.end(), reinterpret_cast<uint8_t*>(data), reinterpret_cast<uint8_t*>(data) + n);
    return n;
}

// The total limit is checked between the reads, as on Windows: a server that sends a byte now and then cannot
// stretch the download.
int on_progress(void* user, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    auto* b = static_cast<CurlBody*>(user);
    if (ms_since(b->t0) > b->total_ms) {
        b->too_long = true;
        return 1;
    }
    return 0;
}

std::string why(CURLcode e, const FetchLimits& lim) {
    switch (e) {
        case CURLE_OPERATION_TIMEDOUT:
            return "the server did not answer in time (" + std::to_string((lim.phase_ms + 999) / 1000) + " s per wait)";
        case CURLE_COULDNT_RESOLVE_HOST: return "the host name could not be resolved";
        case CURLE_COULDNT_CONNECT: return "the connection could not be made";
        case CURLE_RECV_ERROR:
        case CURLE_SEND_ERROR: return "the connection was reset";
        case CURLE_SSL_CONNECT_ERROR:
        case CURLE_PEER_FAILED_VERIFICATION:
        case CURLE_SSL_CERTPROBLEM:
        case CURLE_SSL_CACERT_BADFILE: return "the TLS connection failed (certificate or protocol)";
        case CURLE_TOO_MANY_REDIRECTS:
            return "a redirect was refused (from https to http, or more than " + std::to_string(lim.max_redirects) + ")";
        case CURLE_URL_MALFORMAT:
        case CURLE_UNSUPPORTED_PROTOCOL: return "the URL is not valid";
        case CURLE_WEIRD_SERVER_REPLY: return "the answer was not valid HTTP";
        default: return std::string("libcurl error ") + std::to_string(static_cast<int>(e)) + ": " + curl_easy_strerror(e);
    }
}

Result<std::vector<uint8_t>> download(CURL* curl, std::string_view url, const FetchLimits& lim) {
    const auto t0 = Clock::now();
    if (!starts_with_ci(url, "http://") && !starts_with_ci(url, "https://")) return fail("only http and https URLs are fetched");
    if (url.size() > 8192) return fail("the URL is longer than 8,192 characters");
    for (const char c : url)
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) return fail("the URL holds control characters");
    std::string u(url);
    if (const size_t hash = u.find('#'); hash != std::string::npos) u.resize(hash);   // a fragment is not sent
    curl_easy_reset(curl);
    CurlBody b;
    b.max_bytes = lim.max_bytes, b.t0 = t0, b.total_ms = lim.total_ms;
    curl_easy_setopt(curl, CURLOPT_URL, u.c_str());
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "Nibbler");
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, static_cast<long>(lim.max_redirects));
#if LIBCURL_VERSION_NUM >= 0x075500
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "https");   // as WinHTTP: no redirect to plain http...
#endif
    if (starts_with_ci(url, "http://")) {   // ...unless the request was http already
#if LIBCURL_VERSION_NUM >= 0x075500
        curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
#endif
    }
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, static_cast<long>(lim.phase_ms));
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, static_cast<long>(lim.total_ms));
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1L);   // no byte for a phase: the wait has timed out
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, static_cast<long>((lim.phase_ms + 999) / 1000));
    curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");   // every decompression libcurl has
    curl_easy_setopt(curl, CURLOPT_MAXFILESIZE_LARGE, static_cast<curl_off_t>(lim.max_bytes));
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, on_field);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &b);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, on_body);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &b);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, on_progress);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &b);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    const CURLcode rc = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    if (b.declared > lim.max_bytes)
        return fail("the answer has {} bytes, more than the {} this server fetches", b.declared, mib(lim.max_bytes));
    if (b.too_large || rc == CURLE_FILESIZE_EXCEEDED)
        return fail("the answer is larger than the {} this server fetches", mib(lim.max_bytes));
    if (b.too_long || (rc == CURLE_OPERATION_TIMEDOUT && ms_since(t0) > lim.total_ms))
        return fail("the download took longer than {} s", (lim.total_ms + 999) / 1000);
    if (rc != CURLE_OK) return fail("{}", why(rc, lim));
    if (status < 200 || status > 299) return fail("the server answered HTTP {}", status);
    return std::move(b.body);
}

#endif
}  // namespace

struct UrlFetcher::Impl {
    FetchLimits lim;
    std::once_flag opened;
#ifdef _WIN32
    HINTERNET session = nullptr;
    DWORD open_error = 0;
#else
    // One easy handle per thread (connection threads fetch at the same time); libcurl's global set-up once.
    static CURL* thread_handle() {
        thread_local struct Easy {
            CURL* h = curl_easy_init();
            ~Easy() {
                if (h) curl_easy_cleanup(h);
            }
        } easy;
        return easy.h;
    }
#endif

    mutable std::mutex mu;
    std::list<std::pair<std::string, FetchedBytes>> lru;   // newest first
    std::unordered_map<std::string_view, std::list<std::pair<std::string, FetchedBytes>>::iterator> map;   // keys view into lru
    // Failed URLs: their error until a time, newest first, at most lim.failures_kept.
    struct Failure {
        std::string url, message;
        Clock::time_point until;
    };
    std::list<Failure> failed;
    std::unordered_map<std::string_view, std::list<Failure>::iterator> failed_map;   // keys view into failed
    FetchStats st;

    void forget_failure(std::list<Failure>::iterator it) {
        failed_map.erase(it->url);
        failed.erase(it);
    }

    void keep_failure(std::string_view url, const std::string& message) {
        if (lim.failure_ms == 0 || lim.failures_kept == 0) return;
        std::lock_guard lock(mu);
        if (const auto it = failed_map.find(url); it != failed_map.end()) forget_failure(it->second);
        while (failed.size() >= lim.failures_kept) forget_failure(std::prev(failed.end()));
        failed.push_front({std::string(url), message, Clock::now() + std::chrono::milliseconds(lim.failure_ms)});
        failed_map.emplace(failed.front().url, failed.begin());
    }

    // Keeps `b` under `url` and gives back what is kept there: `b`, or the body another request kept first.
    FetchedBytes keep(std::string_view url, FetchedBytes b) {
        std::lock_guard lock(mu);
        if (const auto it = map.find(url); it != map.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return it->second->second;
        }
        const uint64_t n = b->size();
        if (n > lim.cache_bytes) return b;   // larger than the whole cache: used once, not kept
        while (!lru.empty() && st.bytes_cached + n > lim.cache_bytes) {
            st.bytes_cached -= lru.back().second->size();
            map.erase(lru.back().first);
            lru.pop_back();
            ++st.evictions;
        }
        lru.emplace_front(std::string(url), b);
        map.emplace(lru.front().first, lru.begin());
        st.bytes_cached += n;
        return b;
    }
};

UrlFetcher::UrlFetcher(const FetchLimits& limits) : impl_(std::make_unique<Impl>()) { impl_->lim = limits; }

UrlFetcher::~UrlFetcher() {
#ifdef _WIN32
    if (impl_->session) WinHttpCloseHandle(impl_->session);
#endif
}

Result<FetchedBytes> UrlFetcher::get(std::string_view url) {
    Impl& m = *impl_;
    {
        std::lock_guard lock(m.mu);
        if (const auto it = m.map.find(url); it != m.map.end()) {
            m.lru.splice(m.lru.begin(), m.lru, it->second);
            ++m.st.hits;
            return it->second->second;
        }
        if (const auto it = m.failed_map.find(url); it != m.failed_map.end()) {
            if (Clock::now() < it->second->until) {
                ++m.st.failure_hits;
                return std::unexpected(Error{it->second->message});
            }
            m.forget_failure(it->second);   // expired: try again
        }
    }
#ifdef _WIN32
    std::call_once(m.opened, [&] {
        // A plain name and nothing about this machine; the system's proxy settings (and its automatic proxy
        // script) as every other program here uses them.
        m.session = WinHttpOpen(L"Nibbler", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                WINHTTP_NO_PROXY_BYPASS, 0);
        if (!m.session) m.open_error = GetLastError();
    });
    if (!m.session) return fail("WinHTTP could not start (error {})", m.open_error);
    const auto t0 = Clock::now();
    Result<std::vector<uint8_t>> r = download(m.session, url, m.lim);
#else
    std::call_once(m.opened, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
    CURL* curl = Impl::thread_handle();
    if (!curl) return fail("libcurl could not start");
    const auto t0 = Clock::now();
    Result<std::vector<uint8_t>> r = download(curl, url, m.lim);
#endif
    {
        std::lock_guard lock(m.mu);
        ++m.st.downloads;
        m.st.download_ms += ms_since(t0);
        if (!r) ++m.st.failures;
        else m.st.bytes_downloaded += r->size();
    }
    if (!r) {
        m.keep_failure(url, r.error().message);
        return std::unexpected(std::move(r.error()));
    }
    return m.keep(url, std::make_shared<const std::vector<uint8_t>>(std::move(*r)));
}

FetchStats UrlFetcher::stats() const {
    std::lock_guard lock(impl_->mu);
    FetchStats s = impl_->st;
    s.entries = impl_->map.size();
    s.failures_kept = impl_->failed.size();
    return s;
}

}  // namespace fp4::server
