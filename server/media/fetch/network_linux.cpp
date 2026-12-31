// network_linux.cpp - names and networks as Linux knows them (network.h).
#include "server/media/fetch/network.h"

#include <arpa/inet.h>
#include <curl/curl.h>
#include <ifaddrs.h>
#include <locale.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <utility>

#include "server/media/text.h"

namespace nibbler::media {

namespace {

// One 32-hex-digit IPv6 address of /proc/net/ipv6_route.
bool hex_ipv6(std::string_view s, uint8_t out[16]) {
    if (s.size() != 32) return false;
    for (int i = 0; i < 16; ++i) {
        int v = 0;
        for (int k = 0; k < 2; ++k) {
            const char c = lower(s[static_cast<size_t>(2 * i + k)]);
            if (c >= '0' && c <= '9') v = v * 16 + (c - '0');
            else if (c >= 'a' && c <= 'f') v = v * 16 + (c - 'a' + 10);
            else return false;
        }
        out[i] = static_cast<uint8_t>(v);
    }
    return true;
}

// The routes without a gateway in /proc/net/route (IPv4: destination and mask in hex, host byte order) and
// /proc/net/ipv6_route (destination, prefix length, ..., next hop, metric, refcount, use, flags). False: unreadable.
bool proc_routes(std::vector<LocalNetwork>& out) {
    constexpr unsigned kGateway = 0x0002, kReject = 0x0200;   // RTF_GATEWAY, RTF_REJECT
    std::FILE* f = std::fopen("/proc/net/route", "r");
    if (!f) return false;
    char line[512];
    bool header = true;
    while (std::fgets(line, sizeof line, f)) {
        if (std::exchange(header, false)) continue;
        char iface[64];
        unsigned dest = 0, gateway = 0, flags = 0, mask = 0;
        if (std::sscanf(line, "%63s %x %x %x %*s %*s %*s %x", iface, &dest, &gateway, &flags, &mask) != 5) continue;
        if (gateway != 0 || (flags & (kGateway | kReject))) continue;
        LocalNetwork n;
        n.address.size = 4;
        std::memcpy(n.address.bytes, &dest, 4);   // the kernel's own byte order, which is the address's in memory
        uint8_t m[4];
        std::memcpy(m, &mask, 4);
        for (const uint8_t b : m) n.prefix_bits += std::popcount(b);
        n.route = true;
        out.push_back(n);
    }
    std::fclose(f);
    f = std::fopen("/proc/net/ipv6_route", "r");
    if (!f) return errno == ENOENT;   // a kernel without IPv6
    while (std::fgets(line, sizeof line, f)) {
        char dest[33], src[33], next[33];
        unsigned bits = 0, src_bits = 0, metric = 0, refs = 0, use = 0, flags = 0;
        if (std::sscanf(line, "%32s %x %32s %x %32s %x %x %x %x", dest, &bits, src, &src_bits, next, &metric, &refs, &use,
                        &flags) != 9)
            continue;
        if ((flags & (kGateway | kReject)) || std::string_view(next).find_first_not_of('0') != std::string_view::npos) continue;
        LocalNetwork n;
        if (!hex_ipv6(dest, n.address.bytes) || bits > 128) continue;
        n.address.size = 16;
        n.prefix_bits = static_cast<int>(bits);
        n.route = true;
        out.push_back(n);
    }
    std::fclose(f);
    return true;
}

}  // namespace

std::optional<std::vector<IpAddress>> resolve_name(const std::string& host) {
    std::vector<IpAddress> out;
    const auto add = [&](const sockaddr* sa, size_t len) {
        if (const auto a = address_of(sa, len); a && std::find(out.begin(), out.end(), *a) == out.end()) out.push_back(*a);
    };
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0) return std::nullopt;
    for (const addrinfo* p = res; p; p = p->ai_next) add(p->ai_addr, p->ai_addrlen);
    freeaddrinfo(res);
    if (out.empty()) return std::nullopt;
    return out;
}

std::optional<std::string> ascii_host(std::string_view host) {
    if (std::all_of(host.begin(), host.end(), [](char c) { return static_cast<unsigned char>(c) < 0x80; }))
        return std::string(host);
    // Only a host goes in: characters that end or split a URL's authority would make it another one.
    if (host.find_first_of("/?#@:[]\\ ") != std::string_view::npos) return std::nullopt;
    // libcurl converts with libidn2, which reads its input in the thread's locale; the server runs in the C locale,
    // where nothing beyond ASCII converts, so this thread takes C.UTF-8 for the call (uselocale: this thread only).
    static const locale_t utf8 = newlocale(LC_CTYPE_MASK, "C.UTF-8", static_cast<locale_t>(nullptr));
    if (!utf8) return std::nullopt;
    const auto host_of = [](const std::string& url, unsigned flags) -> std::optional<std::string> {
        CURLU* u = curl_url();
        char* text = nullptr;
        std::optional<std::string> out;
        if (u && curl_url_set(u, CURLUPART_URL, url.c_str(), 0) == CURLUE_OK &&
            curl_url_get(u, CURLUPART_HOST, &text, flags) == CURLUE_OK && text)
            out = text;
        curl_free(text);
        curl_url_cleanup(u);
        return out;
    };
    const locale_t was = uselocale(utf8);
    const auto converted = host_of("http://" + std::string(host) + "/", CURLU_PUNYCODE);
    uselocale(was);
    if (!converted) return std::nullopt;
    // libcurl writes an IPv4 address in dotted decimal only when it reads a URL, so the converted host ("０ｘ７ｆ.１"
    // is "0x7f.1") is read once more to the form a request with it would carry.
    return host_of("http://" + *converted + "/", 0);
}

std::optional<std::vector<LocalNetwork>> local_networks() {
    std::vector<LocalNetwork> out;
    ifaddrs* list = nullptr;
    if (getifaddrs(&list) != 0) return std::nullopt;
    for (const ifaddrs* p = list; p; p = p->ifa_next) {
        if (!p->ifa_addr) continue;
        const size_t len = p->ifa_addr->sa_family == AF_INET6 ? sizeof(sockaddr_in6) : sizeof(sockaddr_in);
        const auto a = address_of(p->ifa_addr, len);
        if (!a) continue;
        int bits = a->size * 8;   // no netmask: the address alone
        if (p->ifa_netmask) {
            if (const auto m = address_of(p->ifa_netmask, len); m && m->size == a->size) {
                bits = 0;
                for (int i = 0; i < m->size && m->bytes[i] == 0xFF; ++i) bits += 8;
                if (bits < a->size * 8) bits += std::countl_one(m->bytes[bits / 8]);
            }
        }
        out.push_back({*a, bits});
    }
    freeifaddrs(list);
    if (!proc_routes(out)) return std::nullopt;
    return out;
}

}  // namespace nibbler::media
