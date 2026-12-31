// address.cpp - the special-purpose address registries as tables of prefixes, and the readers of written addresses
// (address.h).
#include "server/media/fetch/address.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif

#include <algorithm>
#include <array>
#include <cstring>

#include "server/media/text.h"

namespace nibbler::media {

namespace {

struct Range4 {
    uint8_t net[4];
    int bits;
    AddressKind kind;
};

// IANA IPv4 Special-Purpose Address Registry (RFC 6890 and later) and the multicast block: every range in it, also the
// few marked globally reachable (AS112, AMT): a picture is never served from them, and a short complete table is
// easier to check than a judgement per entry. Azure's platform address is public by its number but answers only
// inside Azure, as 169.254.169.254 does elsewhere.
constexpr Range4 kRanges4[] = {
    {{0, 0, 0, 0}, 8, AddressKind::kUnspecified},        // "this network"; Linux connects 0.0.0.0 to itself
    {{10, 0, 0, 0}, 8, AddressKind::kPrivate},
    {{100, 64, 0, 0}, 10, AddressKind::kShared},
    {{127, 0, 0, 0}, 8, AddressKind::kLoopback},
    {{168, 63, 129, 16}, 32, AddressKind::kReserved},    // Azure's WireServer (VM agent, DHCP, DNS)
    {{169, 254, 0, 0}, 16, AddressKind::kLinkLocal},
    {{172, 16, 0, 0}, 12, AddressKind::kPrivate},
    {{192, 0, 0, 0}, 24, AddressKind::kReserved},        // IETF protocol assignments (DS-Lite, PCP, TURN, NAT64 discovery)
    {{192, 0, 2, 0}, 24, AddressKind::kReserved},        // documentation
    {{192, 31, 196, 0}, 24, AddressKind::kReserved},     // AS112
    {{192, 52, 193, 0}, 24, AddressKind::kReserved},     // AMT
    {{192, 88, 99, 0}, 24, AddressKind::kReserved},      // 6to4 relay anycast, deprecated
    {{192, 168, 0, 0}, 16, AddressKind::kPrivate},
    {{192, 175, 48, 0}, 24, AddressKind::kReserved},     // AS112 direct delegation
    {{198, 18, 0, 0}, 15, AddressKind::kReserved},       // benchmarking
    {{198, 51, 100, 0}, 24, AddressKind::kReserved},     // documentation
    {{203, 0, 113, 0}, 24, AddressKind::kReserved},      // documentation
    {{224, 0, 0, 0}, 4, AddressKind::kMulticast},
    {{240, 0, 0, 0}, 4, AddressKind::kReserved},         // and 255.255.255.255, the broadcast
};

struct Range6 {
    uint8_t net[16];
    int bits;
    AddressKind kind;
};

// The special-purpose ranges inside 2000::/3 (everything outside it is not global unicast and never public; 6to4
// 2002::/16 is judged by its IPv4 address before this table).
constexpr Range6 kRanges6[] = {
    {{0x20, 0x01, 0x00, 0x00}, 23, AddressKind::kReserved},         // IETF protocol assignments: Teredo 2001::/32,
                                                                    // benchmarking, AMT, AS112, ORCHID(v2), drone ID
    {{0x20, 0x01, 0x0d, 0xb8}, 32, AddressKind::kReserved},         // documentation
    {{0x26, 0x20, 0x00, 0x4f, 0x80, 0x00}, 48, AddressKind::kReserved},   // AS112 direct delegation
    {{0x3f, 0xff}, 20, AddressKind::kReserved},                     // documentation (RFC 9637)
};

// Digits of one IPv4 part as inet_aton reads them: 0x.. hex, 0.. octal, else decimal; false past 32 bits.
bool ipv4_part(std::string_view s, uint64_t& v) {
    int base = 10;
    if (s.size() > 2 && s[0] == '0' && lower(s[1]) == 'x') {
        base = 16;
        s.remove_prefix(2);
    } else if (s.size() > 1 && s[0] == '0') {
        base = 8;
        s.remove_prefix(1);
    }
    if (s.empty()) return false;
    v = 0;
    for (const char c0 : s) {
        const char c = lower(c0);
        int d = 0;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (base == 16 && c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else return false;
        if (d >= base) return false;
        v = v * static_cast<uint64_t>(base) + static_cast<uint64_t>(d);
        if (v > 0xFFFFFFFFull) return false;
    }
    return true;
}

// The IPv4 tail of an IPv6 address: four decimal parts, 0..255, no leading zeros (inet_pton). A looser reading
// would differ from the parsers that see the same text later ("010" is 8 to inet_aton, 10 to others).
bool parse_ipv4_strict(std::string_view s, uint8_t out[4]) {
    for (int i = 0; i < 4; ++i) {
        const size_t dot = s.find('.');
        if ((i < 3) != (dot != std::string_view::npos)) return false;
        const std::string_view part = s.substr(0, dot);
        if (part.empty() || part.size() > 3 || (part.size() > 1 && part[0] == '0')) return false;
        int v = 0;
        for (const char c : part) {
            if (c < '0' || c > '9') return false;
            v = v * 10 + (c - '0');
        }
        if (v > 255) return false;
        out[i] = static_cast<uint8_t>(v);
        if (dot != std::string_view::npos) s.remove_prefix(dot + 1);
    }
    return true;
}

}  // namespace

bool same_prefix(const uint8_t* a, const uint8_t* b, int bits) noexcept {
    for (int i = 0; bits > 0; ++i, bits -= 8) {
        const int n = bits >= 8 ? 8 : bits;
        const auto mask = static_cast<uint8_t>(0xFF00 >> n);
        if ((a[i] & mask) != (b[i] & mask)) return false;
    }
    return true;
}

// a, a.b, a.b.c, a.b.c.d: the last part fills the bytes the others leave (inet_aton, and so getaddrinfo).
bool parse_ipv4(std::string_view s, uint8_t out[4]) noexcept {
    uint64_t parts[4] = {};
    int n = 0;
    for (;;) {
        const size_t dot = s.find('.');
        if (n == 4 || !ipv4_part(s.substr(0, dot), parts[n])) return false;
        ++n;
        if (dot == std::string_view::npos) break;
        s.remove_prefix(dot + 1);
    }
    for (int i = 0; i < n - 1; ++i)
        if (parts[i] > 255) return false;
    const int last_bytes = 5 - n;   // 4, 3, 2 or 1
    if (last_bytes < 4 && parts[n - 1] >> (8 * last_bytes)) return false;
    uint32_t v = static_cast<uint32_t>(parts[n - 1]);
    for (int i = 0; i < n - 1; ++i) v |= static_cast<uint32_t>(parts[i]) << (24 - 8 * i);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<uint8_t>(v >> (24 - 8 * i));
    return true;
}

// RFC 4291 text: eight groups of hex, one "::" for a run of zeros, an IPv4 tail in the last 32 bits.
bool parse_ipv6(std::string_view s, uint8_t out[16]) noexcept {
    std::array<uint16_t, 8> head{}, tail{};
    int nh = 0, nt = 0;
    bool gap = false;
    if (s.starts_with("::")) {
        gap = true;
        s.remove_prefix(2);
    }
    while (!s.empty()) {
        const size_t colon = s.find(':');
        const std::string_view group = s.substr(0, colon);
        int& n = gap ? nt : nh;
        auto& groups = gap ? tail : head;
        if (group.find('.') != std::string_view::npos) {   // the IPv4 tail: last, and two groups
            uint8_t v4[4] = {};
            if (colon != std::string_view::npos || n > 6 || !parse_ipv4_strict(group, v4)) return false;
            groups[static_cast<size_t>(n++)] = static_cast<uint16_t>(v4[0] << 8 | v4[1]);
            groups[static_cast<size_t>(n++)] = static_cast<uint16_t>(v4[2] << 8 | v4[3]);
            break;
        }
        if (group.empty() || group.size() > 4 || n == 8) return false;
        uint32_t v = 0;
        for (const char c0 : group) {
            const char c = lower(c0);
            if (c >= '0' && c <= '9') v = v * 16 + static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v = v * 16 + static_cast<uint32_t>(c - 'a' + 10);
            else return false;
        }
        groups[static_cast<size_t>(n++)] = static_cast<uint16_t>(v);
        if (colon == std::string_view::npos) break;
        s.remove_prefix(colon + 1);
        if (s.starts_with(":")) {   // "::" in the middle
            if (gap) return false;
            gap = true;
            s.remove_prefix(1);
        } else if (s.empty()) {
            return false;   // a trailing single ':'
        }
    }
    if (gap ? nh + nt > 7 : nh != 8) return false;
    std::array<uint16_t, 8> all{};
    for (int i = 0; i < nh; ++i) all[static_cast<size_t>(i)] = head[static_cast<size_t>(i)];
    for (int i = 0; i < nt; ++i) all[static_cast<size_t>(8 - nt + i)] = tail[static_cast<size_t>(i)];
    for (int i = 0; i < 8; ++i) {
        out[2 * i] = static_cast<uint8_t>(all[static_cast<size_t>(i)] >> 8);
        out[2 * i + 1] = static_cast<uint8_t>(all[static_cast<size_t>(i)]);
    }
    return true;
}

std::string_view strip_ipv6(std::string_view host) noexcept {
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
    if (const size_t pct = host.find('%'); pct != std::string_view::npos) host = host.substr(0, pct);
    return host;
}

std::string_view strip_brackets(std::string_view host) noexcept {
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
    return host;
}

const char* address_kind_name(AddressKind kind) noexcept {
    switch (kind) {
        case AddressKind::kPublic: return "a public address";
        case AddressKind::kUnspecified: return "an unspecified address";
        case AddressKind::kLoopback: return "a loopback address";
        case AddressKind::kPrivate: return "a private network address";
        case AddressKind::kShared: return "a shared (carrier-grade NAT) network address";
        case AddressKind::kLinkLocal: return "a link-local address";
        case AddressKind::kMulticast: return "a multicast address";
        case AddressKind::kReserved: return "a reserved address";
        case AddressKind::kThisMachine: return "an address of this machine";
        case AddressKind::kLocalNetwork: return "an address on this machine's local network";
        case AddressKind::kUnverified: return "a public address that could not be checked (this machine's network list is unavailable)";
    }
    return "a reserved address";
}

std::string IpAddress::text() const {
    char buf[INET6_ADDRSTRLEN] = {};
    if (size == 4) inet_ntop(AF_INET, bytes, buf, sizeof buf);
    else if (size == 16) inet_ntop(AF_INET6, bytes, buf, sizeof buf);
    return buf;
}

std::string IpAddress::url_text() const { return size == 16 ? "[" + text() + "]" : text(); }

AddressKind ipv4_kind(const uint8_t a[4]) noexcept {
    for (const Range4& r : kRanges4)
        if (same_prefix(a, r.net, r.bits)) return r.kind;
    return AddressKind::kPublic;
}

AddressKind ipv6_kind(const uint8_t a[16]) noexcept {
    static constexpr uint8_t kZero[16] = {};
    static constexpr uint8_t kNat64Local[6] = {0x00, 0x64, 0xFF, 0x9B, 0x00, 0x01};
    if (std::memcmp(a, kZero, 16) == 0) return AddressKind::kUnspecified;
    if (std::memcmp(a, kZero, 15) == 0 && a[15] == 1) return AddressKind::kLoopback;
    IpAddress v6;
    std::memcpy(v6.bytes, a, 16);
    v6.size = 16;
    if (const auto v4 = embedded_ipv4(v6)) return ipv4_kind(v4->bytes);
    if (std::memcmp(a, kNat64Local, 6) == 0) return AddressKind::kPrivate;   // 64:ff9b:1::/48, local NAT64
    if (a[0] == 0xFF) return AddressKind::kMulticast;
    if ((a[0] & 0xFE) == 0xFC) return AddressKind::kPrivate;                // fc00::/7, unique local
    if (a[0] == 0xFE && (a[1] & 0xC0) == 0x80) return AddressKind::kLinkLocal;   // fe80::/10
    if (a[0] == 0xFE && (a[1] & 0xC0) == 0xC0) return AddressKind::kPrivate;     // fec0::/10, site-local (deprecated)
    if ((a[0] & 0xE0) != 0x20) return AddressKind::kReserved;               // outside 2000::/3: not global unicast
    for (const Range6& r : kRanges6)
        if (same_prefix(a, r.net, r.bits)) return r.kind;
    return AddressKind::kPublic;
}

AddressKind address_kind(const IpAddress& a) noexcept {
    if (a.size == 4) return ipv4_kind(a.bytes);
    if (a.size == 16) return ipv6_kind(a.bytes);
    return AddressKind::kReserved;
}

std::optional<IpAddress> embedded_ipv4(const IpAddress& a) noexcept {
    static constexpr uint8_t kZero[12] = {};
    static constexpr uint8_t kMapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF};
    static constexpr uint8_t kTranslated[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0, 0};
    static constexpr uint8_t kNat64[12] = {0x00, 0x64, 0xFF, 0x9B};
    if (a.size != 16) return std::nullopt;
    IpAddress v4;
    v4.size = 4;
    // mapped (the form a dual-stack socket reaches 127.0.0.1 with), translated, compatible (deprecated, ::/96),
    // NAT64's well-known prefix (the translator connects to the IPv4 address it carries)
    if (std::memcmp(a.bytes, kMapped, 12) == 0 || std::memcmp(a.bytes, kTranslated, 12) == 0 ||
        std::memcmp(a.bytes, kZero, 12) == 0 || std::memcmp(a.bytes, kNat64, 12) == 0) {
        std::memcpy(v4.bytes, a.bytes + 12, 4);
        return v4;
    }
    if (a.bytes[0] == 0x20 && a.bytes[1] == 0x02) {   // 6to4: 2002:AABB:CCDD::, the relay delivers to AA.BB.CC.DD
        std::memcpy(v4.bytes, a.bytes + 2, 4);
        return v4;
    }
    return std::nullopt;
}

IpAddress unmapped(const IpAddress& a) noexcept {
    static constexpr uint8_t kMapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF};
    if (a.size != 16 || std::memcmp(a.bytes, kMapped, 12) != 0) return a;
    IpAddress v4;
    v4.size = 4;
    std::memcpy(v4.bytes, a.bytes + 12, 4);
    return v4;
}

std::optional<IpAddress> parse_host_address(std::string_view host) noexcept {
    if (host.empty()) return std::nullopt;
    IpAddress a;
    if (host.front() == '[' || host.find(':') != std::string_view::npos) {
        if (!parse_ipv6(strip_ipv6(host), a.bytes)) return std::nullopt;
        a.size = 16;
        return a;
    }
    if (host.back() == '.') host.remove_suffix(1);   // "127.0.0.1." resolves like "127.0.0.1"
    // A name is not an address even when its labels are digits and hex ("0x7f.example" is a name): only the
    // characters of numbers are read as one.
    if (host.find_first_not_of("0123456789abcdefABCDEFxX.") != std::string_view::npos || !parse_ipv4(host, a.bytes))
        return std::nullopt;
    a.size = 4;
    return a;
}

bool localhost_name(std::string_view host) noexcept {
    if (!host.empty() && host.back() == '.') host.remove_suffix(1);
    constexpr std::string_view kLocal = "localhost";
    if (equal_ci(host, kLocal)) return true;
    return host.size() > kLocal.size() + 1 && host[host.size() - kLocal.size() - 1] == '.' &&
           equal_ci(host.substr(host.size() - kLocal.size()), kLocal);
}

std::optional<IpAddress> address_of(const void* sa, size_t len) noexcept {
    sockaddr_storage ss{};
    std::memcpy(&ss, sa, std::min(len, sizeof ss));
    IpAddress a;
    if (ss.ss_family == AF_INET && len >= sizeof(sockaddr_in)) {
        std::memcpy(a.bytes, &reinterpret_cast<const sockaddr_in&>(ss).sin_addr, 4);
        a.size = 4;
        return a;
    }
    if (ss.ss_family == AF_INET6 && len >= sizeof(sockaddr_in6)) {
        std::memcpy(a.bytes, &reinterpret_cast<const sockaddr_in6&>(ss).sin6_addr, 16);
        a.size = 16;
        return a;
    }
    return std::nullopt;
}

}  // namespace nibbler::media
