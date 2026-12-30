// url.cpp - no_proxy, redirects and Host lines (url.h).
#include "server/media/fetch/url.h"

#include "server/media/fetch/address.h"
#include "server/media/text.h"

namespace nibbler::media {

namespace {

// An address and prefix length of a no_proxy entry against the host's address (libcurl's cidr4/cidr6 match: no
// bits, all of them).
bool cidr_match(std::string_view entry, const uint8_t* addr, bool v6) {
    int bits = v6 ? 128 : 32;
    if (const size_t slash = entry.find('/'); slash != std::string_view::npos) {
        const std::string_view b = entry.substr(slash + 1);
        entry = entry.substr(0, slash);
        int n = 0;
        if (b.empty() || b.size() > 3) return false;
        for (const char c : b) {
            if (c < '0' || c > '9') return false;
            n = n * 10 + (c - '0');
        }
        if (n > bits) return false;
        if (n > 0) bits = n;
    }
    uint8_t net[16] = {};
    if (v6 ? !parse_ipv6(strip_ipv6(entry), net) : !parse_ipv4(entry, net)) return false;
    return same_prefix(addr, net, bits);
}

bool no_proxy_match(std::string_view host, std::string_view list) {
    if (host.empty() || list.empty()) return false;
    if (list == "*") return true;
    uint8_t addr[16] = {};
    int type = 0;   // 0 name, 4 IPv4, 6 IPv6
    if (host.front() == '[' || host.find(':') != std::string_view::npos) {
        if (!parse_ipv6(strip_ipv6(host), addr)) return false;
        type = 6;
    } else if (host.find_first_not_of("0123456789.") == std::string_view::npos && parse_ipv4(host, addr)) {
        type = 4;
    } else if (host.back() == '.') {
        host.remove_suffix(1);
    }
    while (!list.empty()) {
        while (!list.empty() && (list.front() == ' ' || list.front() == '\t')) list.remove_prefix(1);
        size_t end = 0;
        while (end < list.size() && list[end] != ' ' && list[end] != '\t' && list[end] != ',') ++end;
        std::string_view token = list.substr(0, end);
        list.remove_prefix(end);
        if (!token.empty()) {
            if (type == 0) {
                if (token.back() == '.') token.remove_suffix(1);
                if (!token.empty() && token.front() == '.') token.remove_prefix(1);
                if (token.size() == host.size() ? equal_ci(token, host)
                                                : token.size() < host.size() && host[host.size() - token.size() - 1] == '.' &&
                                                      equal_ci(token, host.substr(host.size() - token.size())))
                    return true;
            } else if (cidr_match(token, addr, type == 6)) {
                return true;
            }
        }
        while (!list.empty() && (list.front() == ' ' || list.front() == '\t')) list.remove_prefix(1);
        if (list.empty() || list.front() != ',') break;   // libcurl: only commas go on to the next entry
        while (!list.empty() && list.front() == ',') list.remove_prefix(1);
    }
    return false;
}

// RFC 3986 section 5.2.4.
std::string remove_dot_segments(std::string in) {
    std::string out;
    const auto pop = [&] {
        const size_t slash = out.rfind('/');
        out.resize(slash == std::string::npos ? 0 : slash);
    };
    while (!in.empty()) {
        if (in.starts_with("../")) {
            in.erase(0, 3);
        } else if (in.starts_with("./") || in.starts_with("/./")) {
            in.erase(0, 2);
        } else if (in == "/.") {
            in = "/";
        } else if (in.starts_with("/../")) {
            in.erase(0, 3);
            pop();
        } else if (in == "/..") {
            in = "/";
            pop();
        } else if (in == "." || in == "..") {
            in.clear();
        } else {
            const size_t end = in.find('/', 1);
            const size_t n = end == std::string::npos ? in.size() : end;
            out.append(in, 0, n);
            in.erase(0, n);
        }
    }
    return out;
}

}  // namespace

std::string proxy_for(std::string_view scheme, std::string_view host, const GetEnv& getenv) {
    const auto get = [&](const char* name) -> const char* {   // curl_getenv: an empty variable is no variable
        const char* v = getenv(name);
        return v && *v ? v : nullptr;
    };
    const char* no = get("no_proxy");
    if (!no) no = get("NO_PROXY");
    if (no && no_proxy_match(host, no)) return {};
    const char* proxy = nullptr;
    if (equal_ci(scheme, "http")) proxy = get("http_proxy");
    else if (equal_ci(scheme, "https")) proxy = get("https_proxy") ? get("https_proxy") : get("HTTPS_PROXY");
    if (!proxy) proxy = get("all_proxy");
    if (!proxy) proxy = get("ALL_PROXY");
    return proxy ? std::string(proxy) : std::string();
}

std::optional<std::string> resolve_redirect(std::string_view base, std::string_view location) {
    const size_t colon = base.find(':');
    if (colon == std::string_view::npos || base.substr(colon, 3) != "://") return std::nullopt;
    std::string scheme(base.substr(0, colon));
    for (char& c : scheme) c = lower(c);
    if (scheme != "http" && scheme != "https") return std::nullopt;
    std::string_view rest = base.substr(colon + 3);
    rest = rest.substr(0, rest.find('#'));
    const size_t auth_end = rest.find_first_of("/?");
    const std::string_view authority = rest.substr(0, auth_end);
    if (authority.empty()) return std::nullopt;
    const std::string_view after = auth_end == std::string_view::npos ? std::string_view{} : rest.substr(auth_end);
    const size_t q = after.find('?');
    std::string_view path = after.substr(0, q);
    const std::string_view query = q == std::string_view::npos ? std::string_view{} : after.substr(q);
    if (path.empty()) path = "/";
    const std::string origin = scheme + "://" + std::string(authority);

    std::string_view loc = location;
    while (!loc.empty() && (loc.front() == ' ' || loc.front() == '\t')) loc.remove_prefix(1);
    while (!loc.empty() && (loc.back() == ' ' || loc.back() == '\t')) loc.remove_suffix(1);
    loc = loc.substr(0, loc.find('#'));   // a fragment is not sent
    // A scheme: a letter, then letters, digits, "+", "-", "." up to the first ':' (before any '/', '?').
    if (!loc.empty() && ((loc[0] >= 'a' && loc[0] <= 'z') || (loc[0] >= 'A' && loc[0] <= 'Z'))) {
        size_t i = 1;
        while (i < loc.size() && ((loc[i] >= 'a' && loc[i] <= 'z') || (loc[i] >= 'A' && loc[i] <= 'Z') ||
                                  (loc[i] >= '0' && loc[i] <= '9') || loc[i] == '+' || loc[i] == '-' || loc[i] == '.'))
            ++i;
        if (i < loc.size() && loc[i] == ':') return std::string(loc);
    }
    if (loc.starts_with("//")) return scheme + ":" + std::string(loc);
    if (loc.empty()) return origin + std::string(path) + std::string(query);
    const size_t lq = loc.find('?');
    const std::string_view lpath = loc.substr(0, lq);
    const std::string_view lquery = lq == std::string_view::npos ? std::string_view{} : loc.substr(lq);
    if (lpath.empty()) return origin + std::string(path) + std::string(lquery);
    if (lpath.front() == '/') return origin + remove_dot_segments(std::string(lpath)) + std::string(lquery);
    std::string merged(path.substr(0, path.rfind('/') + 1));
    merged += lpath;
    return origin + remove_dot_segments(std::move(merged)) + std::string(lquery);
}

std::string host_line(std::string_view host, uint16_t port, bool https) {
    if (port == (https ? 443 : 80)) return std::string(host);
    return std::string(host) + ":" + std::to_string(port);
}

}  // namespace nibbler::media
