// download_windows.cpp - a download with WinHTTP (download.h), synchronous, on the thread that asks.
//
// WinHTTP has no place between its name lookup and its connect where an address could be refused, and by its own
// redirects it would reach a hop before anything here sees it. So redirects are followed here, one request per hop, and
// every hop is checked before its request: the host in its ASCII form and its spelling, then its addresses by a lookup
// of our own (at least one, all public: whether the system's proxy settings send a request through a proxy is known only
// once it is sent). The request is then held to a checked address, so a name whose answer changes after the check still
// reaches only that address: plain http by the address in the URL and the name in the Host line, which a direct
// connection and a proxy's request line both carry; https by WINHTTP_OPTION_RESOLUTION_HOSTNAME, which WinHTTP resolves
// instead of the name, while the TLS name and the certificate check stay the URL's. A proxy's CONNECT names the URL's
// host whatever is set.
//
// Once the request is sent, the address it went to is read back and must be a checked one, a public one or the proxy's.
//
// The certificate check is told to fetch nothing: Windows would otherwise request the issuer's URL that a server's
// certificate names, any address at all, inside WinHttpSendRequest. The cost, the same as with OpenSSL on Linux: a
// server that leaves out its intermediate certificate fails unless Windows has that certificate already.
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

#include "server/base/base.h"
#include "server/media/fetch/download.h"
#include "server/media/fetch/url.h"
#include "server/media/wide_windows.h"

namespace nibbler::media {

namespace {

// WinHTTP's errors in words a client can act on.
std::string why(DWORD error, const FetchLimits& limits) {
    switch (error) {
        case ERROR_WINHTTP_TIMEOUT: return no_answer_in_time(limits);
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
        case ERROR_WINHTTP_INVALID_URL:
        case ERROR_WINHTTP_UNRECOGNIZED_SCHEME: return "the URL is not valid";
        case ERROR_WINHTTP_INVALID_SERVER_RESPONSE:
        case ERROR_WINHTTP_HEADER_NOT_FOUND: return "the answer was not valid HTTP";
        case ERROR_WINHTTP_AUTO_PROXY_SERVICE_ERROR:
        case ERROR_WINHTTP_UNABLE_TO_DOWNLOAD_SCRIPT:
        case ERROR_WINHTTP_BAD_AUTO_PROXY_SCRIPT: return "the system proxy settings could not be applied";
        default: return "WinHTTP error " + std::to_string(error);
    }
}

struct Handle {
    HINTERNET h = nullptr;
    explicit Handle(HINTERNET x = nullptr) : h(x) {}
    ~Handle() {
        if (h) WinHttpCloseHandle(h);
    }
    Handle(Handle&& o) noexcept : h(std::exchange(o.h, nullptr)) {}
    Handle& operator=(Handle&& o) noexcept {
        std::swap(h, o.h);
        return *this;
    }
};

void set_number(HINTERNET handle, DWORD option, DWORD value) { WinHttpSetOption(handle, option, &value, sizeof value); }

// The address a sent request is connected to: the server's, or the proxy's.
std::optional<IpAddress> connected_address(HINTERNET request) {
    WINHTTP_CONNECTION_INFO info{};
    info.cbSize = sizeof info;
    DWORD n = sizeof info;
    if (!WinHttpQueryOption(request, WINHTTP_OPTION_CONNECTION_INFO, &info, &n)) return std::nullopt;
    return address_of(&info.RemoteAddress, sizeof info.RemoteAddress);
}

// Whether `to` is an address of the proxy that took the request, which the request handle names once it is sent.
bool proxy_address(HINTERNET request, const IpAddress& to, uint32_t timeout_ms) {
    WINHTTP_PROXY_INFO info{};
    DWORD n = sizeof info;
    if (!WinHttpQueryOption(request, WINHTTP_OPTION_PROXY, &info, &n)) return false;
    const bool named = info.dwAccessType == WINHTTP_ACCESS_TYPE_NAMED_PROXY && info.lpszProxy;
    const std::string list = named ? narrow(info.lpszProxy) : std::string();
    if (info.lpszProxy) GlobalFree(info.lpszProxy);
    if (info.lpszProxyBypass) GlobalFree(info.lpszProxyBypass);
    return proxy_list_has(list, to, timeout_ms);
}

class WinHttpDownloader final : public Downloader {
public:
    WinHttpDownloader(const FetchConfig& config, Handle session)
        : limits_(config.limits), guard_(config), session_(std::move(session)) {}
    Result<std::vector<uint8_t>> get(std::string_view url, bool& transient) override;

private:
    FetchLimits limits_;
    AddressGuard guard_;
    Handle session_;
};

Result<std::vector<uint8_t>> WinHttpDownloader::get(std::string_view url, bool& transient) {
    NIBBLER_TRY(check_url(url));
    const double start = mono_ms();
    const auto left = [&] { return limits_.total_ms - (mono_ms() - start); };
    const auto too_long = [&] { return left() < 0; };
    const auto too_long_error = [&] { return fail("{}", took_too_long(limits_)); };
    const auto redirect_error = [&] { return fail("{}", redirect_refused(limits_)); };
    // Every wait gets the phase limit or what is left of the total, whichever is less, so a server that sends a byte now
    // and then cannot stretch the download. WinHTTP's timer is coarse: a wait can end up to 4 s after its limit.
    const auto wait_ms = [&] { return static_cast<int>(std::max(1.0, std::min<double>(limits_.phase_ms, left()))); };
    const auto failed = [&](DWORD error) {   // a WinHTTP call returned FALSE with this error
        if (error == ERROR_WINHTTP_TIMEOUT && too_long()) return too_long_error();
        return fail("{}", why(error, limits_));
    };

    std::string current(url.substr(0, url.find('#')));   // a fragment is not sent
    bool from_https = false;
    for (uint32_t redirects = 0;; ++redirects) {
        const bool redirect = redirects > 0;
        const std::wstring wide = widen(current);
        URL_COMPONENTS parts{};
        parts.dwStructSize = sizeof parts;
        parts.dwHostNameLength = parts.dwUrlPathLength = parts.dwExtraInfoLength = static_cast<DWORD>(-1);
        if (!WinHttpCrackUrl(wide.c_str(), static_cast<DWORD>(wide.size()), 0, &parts)) {
            if (redirect) return redirect_error();
            return fail("the URL is not valid");
        }
        if (parts.nScheme != INTERNET_SCHEME_HTTP && parts.nScheme != INTERNET_SCHEME_HTTPS) {
            if (redirect) return redirect_error();
            return fail("only http and https URLs are fetched");
        }
        const bool https = parts.nScheme == INTERNET_SCHEME_HTTPS;
        if (redirect && from_https && !https) return redirect_error();
        from_https = https;
        if (parts.lpszHostName == nullptr || parts.dwHostNameLength == 0) return fail("the URL names no host");
        const std::wstring host(parts.lpszHostName, parts.dwHostNameLength);
        std::wstring path;
        if (parts.lpszUrlPath) path.assign(parts.lpszUrlPath, parts.dwUrlPathLength);
        if (parts.lpszExtraInfo) path.append(parts.lpszExtraInfo, parts.dwExtraInfoLength);
        if (path.empty() || path[0] != L'/') path.insert(path.begin(), L'/');

        // The host as the request names it and its checked addresses, tried in turn while a connection cannot be made, as
        // WinHTTP tries a name's addresses. Without the guard: WinHTTP's own lookup of the URL's host.
        std::string name = narrow(host);
        if (name.find(':') != std::string::npos && !name.starts_with("[")) name = "[" + name + "]";   // IPv6
        std::vector<IpAddress> checked;
        if (guard_.active()) {
            const auto ascii = ascii_host(name);
            if (!ascii) return fail("the host name {} has no ASCII form (an international name that does not convert)", name);
            name = *ascii;
            auto found = guard_.check_host(name, redirect, true, static_cast<uint32_t>(wait_ms()), &transient);
            if (!found) return std::unexpected(std::move(found.error()));
            checked = std::move(*found);
            if (too_long()) return too_long_error();
        }

        Handle connection, request;   // in this order: a request is closed before its connection
        DWORD send_error = 0;
        for (size_t i = 0; i < std::max<size_t>(checked.size(), 1); ++i) {
            std::optional<IpAddress> pin;
            if (guard_.active()) pin = guard_.test_pin() ? *guard_.test_pin() : checked[i];
            const bool by_url = pin && !https;
            const std::wstring server = by_url ? widen(pin->url_text()) : guard_.active() ? widen(name) : host;
            request = Handle();
            connection = Handle(WinHttpConnect(session_.h, server.c_str(), parts.nPort, 0));
            if (!connection.h) return fail("{}", why(GetLastError(), limits_));
            request = Handle(WinHttpOpenRequest(connection.h, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                                WINHTTP_DEFAULT_ACCEPT_TYPES, https ? WINHTTP_FLAG_SECURE : 0));
            if (!request.h) return fail("{}", why(GetLastError(), limits_));
            const int wait = wait_ms();
            WinHttpSetTimeouts(request.h, wait, wait, wait, wait);
            // The wait for the answer's head has an option of its own (90 s unless it is set).
            set_number(request.h, WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT, static_cast<DWORD>(wait));
            set_number(request.h, WINHTTP_OPTION_REDIRECT_POLICY, WINHTTP_OPTION_REDIRECT_POLICY_NEVER);
            set_number(request.h, WINHTTP_OPTION_DECOMPRESSION, WINHTTP_DECOMPRESSION_FLAG_ALL);
            // On every https request, also with allow_private; WinHTTP takes the option neither on the session nor on a
            // plain request.
            DWORD flags = WINHTTP_SERVER_CERT_CHAIN_DISABLE_AIA;
            if (https && !WinHttpSetOption(request.h, WINHTTP_OPTION_SERVER_CERT_CHAIN_BUILD_FLAGS, &flags, sizeof flags))
                return fail("WinHTTP could not be kept from fetching certificate URLs (error {})", GetLastError());
            if (by_url) {
                const std::wstring line = L"Host: " + widen(host_line(name, parts.nPort, false));
                if (!WinHttpAddRequestHeaders(request.h, line.c_str(), static_cast<DWORD>(-1L),
                                              WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE))
                    return fail("WinHTTP could not be held to the checked address (error {})", GetLastError());
            } else if (pin) {
                std::wstring text = widen(pin->text());
                if (!WinHttpSetOption(request.h, WINHTTP_OPTION_RESOLUTION_HOSTNAME, text.data(),
                                      static_cast<DWORD>(text.size() * sizeof(wchar_t))))
                    return fail("WinHTTP could not be held to the checked address (error {})", GetLastError());
            }
            if (WinHttpSendRequest(request.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0)) {
                send_error = 0;
                break;
            }
            send_error = GetLastError();
            if (send_error != ERROR_WINHTTP_CANNOT_CONNECT && send_error != ERROR_WINHTTP_TIMEOUT) break;
            if (too_long()) break;
        }
        if (send_error != 0) return failed(send_error);
        if (guard_.active()) {
            // A checked address (the pin held), a public one, or the proxy's. Anything else is a connection nothing
            // checked, whatever the handle says about proxies (a bypass entry, a script's DIRECT).
            const auto to = connected_address(request.h);
            if (!to) return fail("the address connected to could not be read, so it could not be checked");
            const bool was_checked = std::any_of(checked.begin(), checked.end(),
                                                 [&](const IpAddress& c) { return unmapped(c) == unmapped(*to); });
            if (!was_checked && guard_.kind(*to) != AddressKind::kPublic &&
                !proxy_address(request.h, *to, static_cast<uint32_t>(wait_ms())))
                return fail("{}", guard_.refusal(name, *to, redirect, "connected to an address that was not checked"));
        }
        if (too_long()) return too_long_error();
        set_number(request.h, WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT, static_cast<DWORD>(wait_ms()));
        if (!WinHttpReceiveResponse(request.h, nullptr)) return failed(GetLastError());
        if (too_long()) return too_long_error();
        DWORD status = 0, size = sizeof status;
        if (!WinHttpQueryHeaders(request.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                 WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX))
            return fail("the answer has no status");
        if (is_redirect(static_cast<long>(status))) {
            DWORD bytes = 0;
            WinHttpQueryHeaders(request.h, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, WINHTTP_NO_OUTPUT_BUFFER,
                                &bytes, WINHTTP_NO_HEADER_INDEX);
            if (bytes == 0 || redirects >= limits_.max_redirects) return redirect_error();
            std::wstring location(bytes / sizeof(wchar_t), L'\0');
            if (!WinHttpQueryHeaders(request.h, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, location.data(), &bytes,
                                     WINHTTP_NO_HEADER_INDEX))
                return redirect_error();
            location.resize(bytes / sizeof(wchar_t));
            const auto next = resolve_redirect(current, narrow(location));
            if (!next || next->size() > kMaxUrl || has_control_characters(*next)) return redirect_error();
            current = *next;
            continue;
        }
        if (status < 200 || status > 299) return fail("the server answered HTTP {}", status);

        uint64_t declared = 0;
        size = sizeof declared;
        const bool has_length = WinHttpQueryHeaders(request.h, WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER64,
                                                    WINHTTP_HEADER_NAME_BY_INDEX, &declared, &size, WINHTTP_NO_HEADER_INDEX);
        if (has_length && declared > limits_.max_bytes)
            return fail("the answer has {} bytes, more than the {} this server fetches", declared, mebibytes(limits_.max_bytes));
        std::vector<uint8_t> body;
        if (has_length) body.reserve(static_cast<size_t>(declared));
        for (;;) {
            set_number(request.h, WINHTTP_OPTION_RECEIVE_TIMEOUT, static_cast<DWORD>(wait_ms()));
            DWORD available = 0;
            if (!WinHttpQueryDataAvailable(request.h, &available)) return failed(GetLastError());
            if (available == 0) return body;
            const size_t at = body.size();
            if (at + available > limits_.max_bytes)
                return fail("the answer is larger than the {} this server fetches", mebibytes(limits_.max_bytes));
            body.resize(at + available);
            DWORD got = 0;
            if (!WinHttpReadData(request.h, body.data() + at, available, &got)) return failed(GetLastError());
            body.resize(at + got);
            if (too_long()) return too_long_error();
        }
    }
}

}  // namespace

Result<std::unique_ptr<Downloader>> Downloader::open(const FetchConfig& config) {
    // The request names the server and nothing about this machine. The proxy is the system's, with its automatic proxy
    // script. (With a proxy named by the tests WinHTTP still sends a request for a loopback address direct.)
    const std::string& proxy = config.tests.proxy;
    Handle session(proxy.empty() ? WinHttpOpen(L"Nibbler", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                               WINHTTP_NO_PROXY_BYPASS, 0)
                                 : WinHttpOpen(L"Nibbler", WINHTTP_ACCESS_TYPE_NAMED_PROXY, widen(proxy).c_str(),
                                               WINHTTP_NO_PROXY_BYPASS, 0));
    if (!session.h) return fail(Fault::broken, "WinHTTP could not start (error {})", GetLastError());
    return std::make_unique<WinHttpDownloader>(config, std::move(session));
}

}  // namespace nibbler::media
