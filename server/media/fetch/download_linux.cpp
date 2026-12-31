// download_linux.cpp - a download with the system's libcurl (download.h): its multi interface driven on the thread that
// asks, so the waits are ours. Each wait (name lookup, connect, TLS, the answer's head, each read) gets the phase limit
// or what is left of the total. Redirects are followed here, one request per hop, so that every rule holds on every hop.
//
// Every hop's host is brought to its ASCII form first and the request carries that form, so the name that is checked is
// the name that is looked up and sent. The proxy is chosen here by libcurl's rules (proxy_for) and set on the handle, so
// it is known which of two cases a hop is. Direct: the host as written first; then libcurl shows each address it is
// about to connect to, and the ones that are not public are refused (libcurl then tries the name's next address).
// Through a proxy: the URL's host is looked up here and every address must be public. The proxy is then held to a
// checked address: plain http by a URL with that address and the name in the Host line (CURLOPT_CONNECT_TO would make
// libcurl tunnel plain http with CONNECT, which proxies often refuse for port 80); https by CURLOPT_CONNECT_TO, where
// the TLS name and the certificate check stay the name's. A redirect's Location is resolved against the URL as the
// client wrote it, never against the address a request was held to.
#include <curl/curl.h>
#include <sys/socket.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <mutex>
#include <string>
#include <utility>

#include "server/base/base.h"
#include "server/media/fetch/download.h"
#include "server/media/fetch/url.h"
#include "server/media/text.h"

namespace nibbler::media {

namespace {

// libcurl's errors in words a client can act on, the same as for WinHTTP's.
std::string why(CURLcode error, const FetchLimits& limits) {
    switch (error) {
        case CURLE_OPERATION_TIMEDOUT: return no_answer_in_time(limits);
        case CURLE_COULDNT_RESOLVE_HOST: return "the host name could not be resolved";
        case CURLE_COULDNT_CONNECT: return "the connection could not be made";
        case CURLE_SEND_ERROR:
        case CURLE_RECV_ERROR:
        case CURLE_GOT_NOTHING:
        case CURLE_PARTIAL_FILE: return "the connection was reset";
        case CURLE_SSL_CONNECT_ERROR:
        case CURLE_PEER_FAILED_VERIFICATION:
        case CURLE_SSL_CERTPROBLEM:
        case CURLE_SSL_CIPHER:
        case CURLE_SSL_CACERT_BADFILE:
        case CURLE_SSL_ISSUER_ERROR:
        case CURLE_SSL_INVALIDCERTSTATUS:
        case CURLE_SSL_PINNEDPUBKEYNOTMATCH:
        case CURLE_USE_SSL_FAILED: return "the TLS connection failed (certificate or protocol)";
        case CURLE_TOO_MANY_REDIRECTS: return redirect_refused(limits);
        case CURLE_URL_MALFORMAT:
        case CURLE_UNSUPPORTED_PROTOCOL: return "the URL is not valid";
        case CURLE_WEIRD_SERVER_REPLY:
        case CURLE_BAD_CONTENT_ENCODING: return "the answer was not valid HTTP";
        case CURLE_COULDNT_RESOLVE_PROXY: return "the system proxy settings could not be applied";
        default: return "libcurl error " + std::to_string(static_cast<int>(error)) + " (" + curl_easy_strerror(error) + ")";
    }
}

// A URL taken apart by libcurl's own parser, the one the request will use.
struct Url {
    CURLU* h = curl_url();
    Url() = default;
    ~Url() { curl_url_cleanup(h); }
    Url(const Url&) = delete;
    Url& operator=(const Url&) = delete;
    CURLUcode set(CURLUPart what, const char* text, unsigned flags = 0) {
        return h ? curl_url_set(h, what, text, flags) : CURLUE_OUT_OF_MEMORY;
    }
    std::string part(CURLUPart what, unsigned flags = 0) const {
        char* text = nullptr;
        std::string out;
        if (h && curl_url_get(h, what, &text, flags) == CURLUE_OK && text) out = text;
        curl_free(text);
        return out;
    }
};

struct HeaderList {
    curl_slist* list = nullptr;
    HeaderList() = default;
    ~HeaderList() { curl_slist_free_all(list); }
    HeaderList(const HeaderList&) = delete;
    HeaderList& operator=(const HeaderList&) = delete;
    void add(const std::string& line) { list = curl_slist_append(list, line.c_str()); }
};

// One hop's state, as libcurl's callbacks see it.
struct Hop {
    CURL* easy = nullptr;
    const FetchLimits* limits = nullptr;
    std::vector<uint8_t>* body = nullptr;
    double moved = 0;           // when the transfer last got somewhere: the phase limit counts from here
    int64_t declared = -1;      // Content-Length of the head being read; -1: none
    bool redirect = false;      // the head read last is a redirect's: its body is not kept
    std::string location;       // the Location line of the head read last
    std::string error;          // set by a callback that ends the transfer
    // For the address check of a direct hop:
    const AddressGuard* guard = nullptr;
    std::string host;
    bool after_redirect = false;
    std::string refused;        // the sentence for the first address refused
    int allowed = 0;            // addresses let through
};

// The address libcurl is about to connect to. CURL_SOCKET_BAD makes it try the name's next one, or fail to connect.
curl_socket_t open_public_socket(void* user, curlsocktype purpose, curl_sockaddr* a) {
    Hop& hop = *static_cast<Hop*>(user);
    try {   // a C callback: nothing may leave it
        // a->addr is declared a sockaddr, and libcurl keeps room for a sockaddr_in6 behind it
        const auto to = address_of(reinterpret_cast<const char*>(a) + offsetof(curl_sockaddr, addr), a->addrlen);
        if (purpose != CURLSOCKTYPE_IPCXN || !to || hop.guard->kind(*to) != AddressKind::kPublic) {
            if (hop.refused.empty())
                hop.refused = to ? hop.guard->refusal(hop.host, *to, hop.after_redirect)
                                 : "the connection would go to an address that is neither IPv4 nor IPv6; "
                                   "--image-fetch-private allows it";
            return CURL_SOCKET_BAD;
        }
    } catch (...) {
        if (hop.refused.empty()) hop.refused = "the address could not be checked";
        return CURL_SOCKET_BAD;
    }
    ++hop.allowed;
    return socket(a->family, a->socktype | SOCK_CLOEXEC, a->protocol);
}

// A head arrives line by line; an empty line ends it. The status and a declared length over the limit are looked at
// then, before a byte of the body is read.
size_t on_head(char* data, size_t size, size_t count, void* user) {
    Hop& hop = *static_cast<Hop*>(user);
    const std::string_view line(data, size * count);
    hop.moved = mono_ms();
    if (starts_with_ci(line, "http/")) {   // a new head (after a 100 Continue, say)
        hop.declared = -1;
        hop.location.clear();
    } else if (starts_with_ci(line, "location:")) {
        hop.location.assign(trim(line.substr(9)));
    } else if (starts_with_ci(line, "content-length:")) {
        const std::string_view v = trim(line.substr(15));
        if (!v.empty() && v[0] >= '0' && v[0] <= '9')
            hop.declared = static_cast<int64_t>(std::strtoull(std::string(v).c_str(), nullptr, 10));
    } else if (line == "\r\n" || line == "\n") {
        long status = 0;
        curl_easy_getinfo(hop.easy, CURLINFO_RESPONSE_CODE, &status);
        if (status >= 100 && status <= 199) return line.size();   // the real head follows
        hop.redirect = is_redirect(status);
        if (hop.redirect) return line.size();
        if (status < 200 || status > 299) {
            hop.error = std::format("the server answered HTTP {}", status);
            return 0;
        }
        if (hop.declared >= 0 && static_cast<uint64_t>(hop.declared) > hop.limits->max_bytes) {
            hop.error = std::format("the answer has {} bytes, more than the {} this server fetches", hop.declared,
                                    mebibytes(hop.limits->max_bytes));
            return 0;
        }
        if (hop.declared > 0) hop.body->reserve(static_cast<size_t>(hop.declared));
    }
    return line.size();
}

// The body as libcurl hands it over, already decompressed, so the limit counts what would be kept.
size_t on_body(char* data, size_t size, size_t count, void* user) {
    Hop& hop = *static_cast<Hop*>(user);
    const size_t n = size * count;
    hop.moved = mono_ms();
    if (hop.redirect) return n;
    if (hop.body->size() + n > hop.limits->max_bytes) {
        hop.error = std::format("the answer is larger than the {} this server fetches", mebibytes(hop.limits->max_bytes));
        return 0;
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(data);
    hop.body->insert(hop.body->end(), bytes, bytes + n);
    return n;
}

// How many of the steps before the answer are behind the transfer: name lookup, connect, TLS, request sent.
int steps_done(CURL* easy) {
    int n = 0;
    for (const CURLINFO what : {CURLINFO_NAMELOOKUP_TIME_T, CURLINFO_CONNECT_TIME_T, CURLINFO_APPCONNECT_TIME_T,
                                CURLINFO_PRETRANSFER_TIME_T}) {
        curl_off_t t = 0;
        if (curl_easy_getinfo(easy, what, &t) == CURLE_OK && t > 0) ++n;
    }
    return n;
}

// A multi handle owns the connections it has open and its certificate store; the easy handle is the request.
struct Handles {
    CURLM* multi = nullptr;
    CURL* easy = nullptr;
};

class CurlDownloader final : public Downloader {
public:
    explicit CurlDownloader(const FetchConfig& config)
        : limits_(config.limits), test_proxy_(config.tests.proxy), guard_(config) {
        // libcurl would send "Accept: */*", which WinHTTP does not: a server that chooses a picture's format by it should
        // give both systems the same bytes.
        headers_.add("Accept:");
    }
    ~CurlDownloader() override {
        for (const Handles& h : idle_) drop(h);
    }
    Result<std::vector<uint8_t>> get(std::string_view url, bool& transient) override;

private:
    static constexpr size_t kKept = 4;   // idle pairs; more requests at once make their own and drop them after

    static void drop(Handles h) {
        if (h.easy) curl_easy_cleanup(h.easy);
        if (h.multi) curl_multi_cleanup(h.multi);
    }
    Handles take() {
        {
            std::lock_guard lock(mu_);
            if (!idle_.empty()) {
                const Handles h = idle_.back();
                idle_.pop_back();
                return h;
            }
        }
        const Handles h{curl_multi_init(), curl_easy_init()};
        if (h.multi && h.easy) return h;
        drop(h);
        return {};
    }
    void give_back(Handles h) {
        {
            std::lock_guard lock(mu_);
            if (idle_.size() < kKept) {
                idle_.push_back(h);
                return;
            }
        }
        drop(h);
    }

    FetchLimits limits_;
    std::string test_proxy_;
    AddressGuard guard_;
    HeaderList headers_;   // of every request without a list of its own
    std::mutex mu_;
    std::vector<Handles> idle_;
};

Result<std::vector<uint8_t>> CurlDownloader::get(std::string_view url, bool& transient) {
    NIBBLER_TRY(check_url(url));
    const double start = mono_ms();
    const auto left = [&] { return limits_.total_ms - (mono_ms() - start); };
    const auto too_long_error = [&] { return fail("{}", took_too_long(limits_)); };
    const auto redirect_error = [&] { return fail("{}", redirect_refused(limits_)); };

    std::string current(url.substr(0, url.find('#')));   // a fragment is not sent
    std::string scheme;
    {
        Url u;
        // CURLU_URLENCODE: blanks and bytes over 0x7F in the path are sent percent-encoded, as WinHTTP sends them
        const CURLUcode rc = u.set(CURLUPART_URL, current.c_str(), CURLU_URLENCODE);
        if (rc == CURLUE_NO_HOST) return fail("the URL names no host");
        if (rc != CURLUE_OK) return fail("the URL is not valid");
        if (u.part(CURLUPART_HOST).empty()) return fail("the URL names no host");
        scheme = u.part(CURLUPART_SCHEME);
        current = u.part(CURLUPART_URL);
    }

    const Handles h = take();
    if (!h.easy) return fail(Fault::broken, "libcurl could not start");
    struct GiveBack {
        CurlDownloader& owner;
        Handles h;
        ~GiveBack() { owner.give_back(h); }
    } give_back_at_the_end{*this, h};

    std::vector<uint8_t> body;
    for (uint32_t redirects = 0;; ++redirects) {
        Hop hop;
        hop.easy = h.easy;
        hop.limits = &limits_;
        hop.body = &body;
        hop.moved = mono_ms();
        hop.guard = &guard_;
        hop.after_redirect = redirects > 0;
        curl_easy_reset(h.easy);   // options only: the connections and the certificate store stay
        curl_easy_setopt(h.easy, CURLOPT_PROTOCOLS_STR, "http,https");
        curl_easy_setopt(h.easy, CURLOPT_HTTP_VERSION, static_cast<long>(CURL_HTTP_VERSION_1_1));   // what WinHTTP speaks
        curl_easy_setopt(h.easy, CURLOPT_USERAGENT, "Nibbler");   // nothing about this machine
        curl_easy_setopt(h.easy, CURLOPT_ACCEPT_ENCODING, "gzip, deflate");
        curl_easy_setopt(h.easy, CURLOPT_FOLLOWLOCATION, 0L);
        curl_easy_setopt(h.easy, CURLOPT_NOSIGNAL, 1L);         // threads: no SIGALRM for the name lookup
        curl_easy_setopt(h.easy, CURLOPT_SUPPRESS_CONNECT_HEADERS, 1L);   // a proxy's CONNECT answer is not the head
        curl_easy_setopt(h.easy, CURLOPT_HEADERFUNCTION, on_head);
        curl_easy_setopt(h.easy, CURLOPT_HEADERDATA, &hop);
        curl_easy_setopt(h.easy, CURLOPT_WRITEFUNCTION, on_body);
        curl_easy_setopt(h.easy, CURLOPT_WRITEDATA, &hop);

        // The URL as the request carries it. libcurl would convert an international name itself only in a UTF-8 locale,
        // and then after the check.
        std::string request_url = current, port;
        {
            Url u;
            if (u.set(CURLUPART_URL, current.c_str()) != CURLUE_OK) return fail("the URL is not valid");
            const std::string raw = u.part(CURLUPART_HOST);
            const auto ascii = ascii_host(raw);
            if (!ascii) return fail("the host name {} has no ASCII form (an international name that does not convert)", raw);
            hop.host = *ascii;
            if (hop.host != raw) {
                if (u.set(CURLUPART_HOST, hop.host.c_str()) != CURLUE_OK) return fail("the URL is not valid");
                request_url = u.part(CURLUPART_URL);
            }
            port = u.part(CURLUPART_PORT, CURLU_DEFAULT_PORT);
        }
        // This hop's CURLOPT_RESOLVE or CURLOPT_CONNECT_TO entry and its own header lines. They live longer than the
        // transfer (`remove` below).
        HeaderList pins, headers;
        // With every address allowed libcurl reads the proxy from the environment itself. Otherwise it is chosen here and
        // set ("" for none), and CURLOPT_NOPROXY "" keeps libcurl from reading no_proxy: where its reading and
        // proxy_for's differed, a hop that was given a proxy here would go direct, unchecked.
        if (guard_.active() || !test_proxy_.empty()) {
            const std::string proxy =
                !test_proxy_.empty()
                    ? (test_proxy_.find("://") != std::string::npos ? test_proxy_ : "http://" + test_proxy_)
                    : proxy_for(scheme, hop.host, [](const char* name) -> const char* { return std::getenv(name); });
            curl_easy_setopt(h.easy, CURLOPT_PROXY, proxy.c_str());
            curl_easy_setopt(h.easy, CURLOPT_NOPROXY, "");
            if (guard_.active()) {
                const bool direct = proxy.empty();
                const double wait = std::max(1.0, std::min<double>(limits_.phase_ms, left()));
                auto checked = guard_.check_host(hop.host, hop.after_redirect, !direct, static_cast<uint32_t>(wait), &transient);
                if (!checked) return std::unexpected(std::move(checked.error()));
                const bool is_name = !parse_host_address(hop.host);
                if (direct) {
                    // The tests' names as libcurl's lookup answers. "+": the entry ages out of the name cache as a
                    // looked-up one does, instead of staying for good.
                    std::vector<IpAddress> to;
                    if (guard_.test_pin()) to = {*guard_.test_pin()};
                    else if (const auto* t = guard_.test_addresses(hop.host)) to = *t;
                    if (is_name && !to.empty()) {
                        std::string entry = "+" + hop.host + ":" + port + ":";
                        for (size_t i = 0; i < to.size(); ++i) entry += (i ? "," : "") + to[i].url_text();
                        pins.add(entry);
                        curl_easy_setopt(h.easy, CURLOPT_RESOLVE, pins.list);
                    }
                    curl_easy_setopt(h.easy, CURLOPT_OPENSOCKETFUNCTION, open_public_socket);
                    curl_easy_setopt(h.easy, CURLOPT_OPENSOCKETDATA, &hop);
                } else if (is_name) {
                    const IpAddress pin = guard_.test_pin() ? *guard_.test_pin() : pin_for_proxy(*checked);
                    if (scheme == "http") {
                        Url u;
                        if (u.set(CURLUPART_URL, request_url.c_str()) != CURLUE_OK ||
                            u.set(CURLUPART_HOST, pin.url_text().c_str()) != CURLUE_OK)
                            return fail("the URL is not valid");
                        request_url = u.part(CURLUPART_URL);
                        headers.add("Accept:");
                        headers.add("Host: " + host_line(hop.host, static_cast<uint16_t>(std::atoi(port.c_str())), false));
                    } else {
                        // Empty host and port: this hop's, whatever spelling libcurl compares (a trailing dot, case).
                        pins.add("::" + pin.url_text() + ":" + port);
                        curl_easy_setopt(h.easy, CURLOPT_CONNECT_TO, pins.list);
                    }
                }
            }
        }
        curl_easy_setopt(h.easy, CURLOPT_URL, request_url.c_str());
        curl_easy_setopt(h.easy, CURLOPT_HTTPHEADER, headers.list ? headers.list : headers_.list);

        if (curl_multi_add_handle(h.multi, h.easy) != CURLM_OK) return fail(Fault::broken, "libcurl could not start");
        struct Remove {   // taking the request off the multi handle ends a transfer that is still running
            Handles h;
            ~Remove() { curl_multi_remove_handle(h.multi, h.easy); }
        } remove{h};

        CURLcode result = CURLE_OK;
        int steps = 0;
        for (bool done = false; !done;) {
            int running = 0;
            if (const CURLMcode mc = curl_multi_perform(h.multi, &running); mc != CURLM_OK)
                return fail("libcurl error: {}", curl_multi_strerror(mc));
            int queued = 0;
            while (const CURLMsg* msg = curl_multi_info_read(h.multi, &queued)) {
                if (msg->msg == CURLMSG_DONE && msg->easy_handle == h.easy) {
                    result = msg->data.result;
                    done = true;
                }
            }
            if (done) break;
            if (const int now_done = steps_done(h.easy); now_done != steps) {
                steps = now_done;
                hop.moved = mono_ms();
            }
            const double total_left = left(), phase_left = limits_.phase_ms - (mono_ms() - hop.moved);
            if (total_left <= 0) return too_long_error();
            if (phase_left <= 0) return fail("{}", no_answer_in_time(limits_));
            // Sleeps until a socket has something, libcurl's own timers are due, or the nearer limit passes.
            curl_multi_poll(h.multi, nullptr, 0, static_cast<int>(std::min(total_left, phase_left)) + 1, nullptr);
        }
        if (!hop.error.empty()) return fail("{}", hop.error);
        if (result != CURLE_OK) {
            // When an address was refused and no connection was made, the refusal: that is what the URL's sender can act
            // on. When a connection was made and then failed (TLS, a reset), that failure.
            if (!hop.refused.empty() && (hop.allowed == 0 || result == CURLE_COULDNT_CONNECT)) return fail("{}", hop.refused);
            return fail("{}", why(result, limits_));
        }
        if (left() < 0) return too_long_error();

        long status = 0;
        curl_easy_getinfo(h.easy, CURLINFO_RESPONSE_CODE, &status);
        if (!is_redirect(status)) {
            if (status < 200 || status > 299) return fail("the server answered HTTP {}", status);
            return body;
        }
        if (hop.location.empty() || redirects >= limits_.max_redirects) return redirect_error();
        const auto next = resolve_redirect(current, hop.location);
        if (!next || next->size() > kMaxUrl || has_control_characters(*next)) return redirect_error();
        Url u;
        if (u.set(CURLUPART_URL, next->c_str(), CURLU_URLENCODE) != CURLUE_OK) return redirect_error();
        const std::string to = u.part(CURLUPART_SCHEME);
        if ((to != "http" && to != "https") || (scheme == "https" && to == "http")) return redirect_error();
        scheme = to;
        u.set(CURLUPART_FRAGMENT, nullptr);
        current = u.part(CURLUPART_URL);
        body.clear();
    }
}

}  // namespace

Result<std::unique_ptr<Downloader>> Downloader::open(const FetchConfig& config) {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) return fail(Fault::broken, "libcurl could not start");
    return std::make_unique<CurlDownloader>(config);
}

}  // namespace nibbler::media
