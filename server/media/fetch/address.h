// address.h - internet addresses as the fetcher judges them: what an address is by the public registries, and hosts that
// are written as addresses. Pure functions, any thread. Which addresses are allowed is guard.h's business.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace nibbler::media {

enum class AddressKind : uint8_t {
    kPublic,
    kUnspecified,    // 0.0.0.0/8, ::
    kLoopback,       // 127/8, ::1
    kPrivate,        // 10/8, 172.16/12, 192.168/16, fc00::/7, fec0::/10, 64:ff9b:1::/48
    kShared,         // 100.64/10 (carrier-grade NAT, also used by VPNs)
    kLinkLocal,      // 169.254/16 (cloud metadata services), fe80::/10
    kMulticast,      // 224/4, ff00::/8
    kReserved,       // the other special-purpose ranges: documentation, benchmarking, 240/4, 2001::/23, Azure's ...
    // Only AddressGuard::kind() gives these:
    kThisMachine,    // one of this machine's interface addresses
    kLocalNetwork,   // on a link of this machine: an interface's prefix, its /64, an on-link route
    kUnverified,     // public by the registries, but this machine's networks could not be read
};

// A few words for the log, with the article: "a loopback address", "an address of this machine".
const char* address_kind_name(AddressKind kind) noexcept;

// An IPv4 or IPv6 address in network byte order.
struct IpAddress {
    uint8_t bytes[16] = {};
    uint8_t size = 0;   // 4: IPv4, 16: IPv6
    bool operator==(const IpAddress&) const = default;
    std::string text() const;       // "127.0.0.1", "::1"
    std::string url_text() const;   // as a URL's host: "127.0.0.1", "[::1]"
};

// a[0] is the first byte as written (127 of 127.0.0.1).
AddressKind ipv4_kind(const uint8_t a[4]) noexcept;
// The forms that carry an IPv4 address (IPv4-mapped ::ffff:0:0/96, IPv4-translated ::ffff:0:0:0/96, IPv4-compatible
// ::/96, NAT64 64:ff9b::/96, 6to4 2002::/16) are judged by that address. Only global unicast (2000::/3) can be public,
// and not its special ranges (2001::/23 with Teredo, documentation, ...).
AddressKind ipv6_kind(const uint8_t a[16]) noexcept;
AddressKind address_kind(const IpAddress& a) noexcept;

// The IPv4 address an IPv6 address of one of those forms carries: a connection to it ends there.
std::optional<IpAddress> embedded_ipv4(const IpAddress& a) noexcept;
// The form for comparing: an IPv4-mapped address (what a dual-stack socket reports for an IPv4 peer) as its IPv4
// address, any other as it is.
IpAddress unmapped(const IpAddress& a) noexcept;

// The first `bits` bits of a and b agree.
bool same_prefix(const uint8_t* a, const uint8_t* b, int bits) noexcept;

// IPv4 as inet_aton reads it: a, a.b, a.b.c or a.b.c.d, each part decimal, 0x.. or octal 0..
bool parse_ipv4(std::string_view s, uint8_t out[4]) noexcept;
// IPv6 as RFC 4291 writes it, without brackets and zone. An IPv4 tail is read strictly.
bool parse_ipv6(std::string_view s, uint8_t out[16]) noexcept;
// "[addr]" or "addr" without brackets and zone ("%eth0", "%25eth0"), and without brackets alone.
std::string_view strip_ipv6(std::string_view host) noexcept;
std::string_view strip_brackets(std::string_view host) noexcept;

// A host written as an address, in the forms a name lookup accepts (127.1, 0x7f.0.0.1, 2130706433, a trailing dot, or
// IPv6 with or without brackets and zone). nullopt: a name.
std::optional<IpAddress> parse_host_address(std::string_view host) noexcept;

// "localhost" and the names under .localhost, which never leave the machine (RFC 6761); a trailing dot is allowed.
bool localhost_name(std::string_view host) noexcept;

// The address in a sockaddr_in or sockaddr_in6: `sa` points at one of `len` bytes. nullopt for other families.
std::optional<IpAddress> address_of(const void* sa, size_t len) noexcept;

}  // namespace nibbler::media
