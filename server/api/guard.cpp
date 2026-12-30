// guard.cpp - the checks before a request is answered (guard.h).
#include "server/api/guard.h"

#include <algorithm>
#include <charconv>
#include <format>

namespace nibbler::api {

namespace {

// Takes as long for a wrong key as for the right one.
bool same_key(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char d = 0;
    for (size_t i = 0; i < a.size(); ++i) d |= static_cast<unsigned char>(a[i] ^ b[i]);
    return d == 0;
}

// The name in "name:port", "[v6]:port" or an origin's authority: lower case, no port, no brackets, no final dot.
std::string name_of(std::string_view host) {
    if (host.starts_with('[')) return lower(host.substr(1, host.find(']') - 1));
    if (const size_t colon = host.rfind(':'); colon != host.npos && host.find(':') == colon) host = host.substr(0, colon);
    while (host.ends_with('.')) host.remove_suffix(1);
    return lower(host);
}

bool is_address(std::string_view name) {
    if (name.contains(':'))
        return name.find_first_not_of("0123456789abcdef:.%") == name.npos;
    int parts = 0;
    for (;; ++parts) {
        unsigned v = 0;
        const auto [end, e] = std::from_chars(name.data(), name.data() + name.size(), v);
        if (e != std::errc() || v > 255 || end - name.data() > 3) return false;
        name.remove_prefix(static_cast<size_t>(end - name.data()));
        if (name.empty()) return parts == 3;
        if (name.front() != '.') return false;
        name.remove_prefix(1);
    }
}

bool is_loopback(std::string_view name) {
    return name == "localhost" || name.ends_with(".localhost") || name == "127.0.0.1" || name == "::1";
}

// "*" is any name, ".example.com" that one and all below it.
bool listed(const std::vector<std::string>& list, std::string_view name) {
    return std::ranges::any_of(list, [&](const std::string& entry) {
        const std::string e = lower(entry);
        return e == "*" || e == name ||
               (e.starts_with('.') && (name == std::string_view(e).substr(1) || name.ends_with(e)));
    });
}

Problem forbidden(std::string sentence) { return Problem(403, "forbidden", std::move(sentence)); }

}  // namespace

Guard::Guard(const Settings& settings, const std::vector<std::string>& computer_names) : settings_(settings) {
    for (const std::string& n : computer_names)
        if (!n.empty()) names_.insert(lower(n));
    const std::string host = name_of(settings.host);
    names_.insert(host);
    // The name Docker gives this computer inside a container, when containers can reach the server at all.
    if (!is_loopback(host)) names_.insert("host.docker.internal");
}

bool Guard::own_name(std::string_view name) const { return is_loopback(name) || names_.contains(name); }

std::optional<Problem> Guard::check_key(const http::Request& in) const {
    if (settings_.api_key.empty()) return {};   // a key that is sent all the same is ignored
    const std::string_view bearer = in.header("authorization");
    if (bearer.size() > 7 && lower(bearer.substr(0, 7)) == "bearer " && same_key(bearer.substr(7), settings_.api_key)) return {};
    if (same_key(in.header("x-api-key"), settings_.api_key)) return {};
    return Problem(401, "authentication_error", "missing or wrong API key");
}

std::optional<Problem> Guard::check_host(const http::Request& in) const {
    const std::string_view host = in.header("host");
    if (!settings_.api_key.empty() || host.empty()) return {};
    const std::string name = name_of(host);
    if (is_address(name) || own_name(name) || listed(settings_.allowed_hosts, name)) return {};
    return forbidden(std::format("the host name '{}' is not allowed: use the IP address or localhost, or start the server with "
                                 "--allowed-host {} or an API key", host, name));
}

bool Guard::page_allowed(const http::Request& in) const {
    const std::string_view sent = in.header("origin");
    if (!sent.data()) return false;
    if (!settings_.api_key.empty()) return true;   // the key decides
    const std::string origin = lower(sent);
    const size_t scheme = origin.find("://");
    const bool web = scheme == origin.npos || origin.starts_with("http://") || origin.starts_with("https://");
    // An application's own scheme (an editor, an extension) is no page of the web.
    bool ok = !web || listed(settings_.trusted_origins, origin);
    if (!ok && scheme != origin.npos) {
        const std::string_view authority = std::string_view(origin).substr(scheme + 3);
        const std::string name = name_of(authority);
        // This server's own page, or one on this computer by name. No other address is trusted: any page may have one.
        ok = lower(in.header("host")) == authority || is_loopback(name) || (own_name(name) && !is_address(name));
    }
    return ok;
}

std::optional<Problem> Guard::check_page(const http::Request& in) const {
    const std::string_view sent = in.header("origin");
    if (!settings_.api_key.empty() || !sent.data()) return {};
    if (!page_allowed(in))
        return forbidden(std::format("the web page {} may not use this server: start it with --trusted-origin {} or an API key",
                                     sent, sent));
    if (!lower(in.header("content-type")).starts_with("application/json"))
        return Problem(415, "invalid_request_error", "send application/json");
    return {};
}

std::optional<Problem> Guard::check_near(const http::Request& in) const {
    if (!settings_.api_key.empty()) return {};
    const std::string_view from = in.remote;
    const bool proxied = in.header("forwarded").data() || in.header("x-forwarded-for").data();
    if (!proxied && (from.starts_with("127.") || from.starts_with("[::1]") || from.starts_with("[::ffff:127.")))
        return {};
    return forbidden("without an API key only this computer may load and unload models");
}

}  // namespace nibbler::api
