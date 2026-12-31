// rule_tests.cpp - the rules of the fetcher without a connection: what an address is by the registries, in every written
// form; host names in their ASCII form; the guard's sentences and what it logs; this machine's networks; libcurl's choice
// of a proxy from the environment; and redirects made absolute.
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netinet/in.h>
#include <sys/socket.h>
#endif

#include <chrono>
#include <map>
#include <optional>

#include "server/media/fetch/network.h"
#include "server/media/fetch/url.h"
#include "tests/media/fetch_tests.h"

namespace nibbler::media::test {

namespace {

const char* kind_text(std::optional<AddressKind> k) { return k ? address_kind_name(*k) : "not an address"; }

std::optional<AddressKind> kind_of(std::string_view host) {
    const auto a = parse_host_address(host);
    if (!a) return std::nullopt;
    return address_kind(*a);
}

void test_classifier() {
    struct Case {
        const char* host;
        std::optional<AddressKind> want;
    };
    using K = AddressKind;
    // Addresses in 192.168/16 are written as two literals: a search of the sources for a home network's addresses then
    // finds real ones only.
    const Case table[] = {
        // IPv4, the ranges and their edges
        {"127.0.0.1", K::kLoopback}, {"127.255.255.254", K::kLoopback}, {"0.0.0.0", K::kUnspecified},
        {"0.1.2.3", K::kUnspecified}, {"10.0.0.1", K::kPrivate}, {"10.255.255.255", K::kPrivate},
        {"172.16.0.1", K::kPrivate}, {"172.31.255.255", K::kPrivate}, {"172.15.255.255", K::kPublic},
        {"172.32.0.1", K::kPublic}, {"192." "168.0.1", K::kPrivate}, {"192.169.0.1", K::kPublic},
        {"100.64.0.1", K::kShared}, {"100.127.255.255", K::kShared}, {"100.63.255.255", K::kPublic},
        {"100.128.0.1", K::kPublic}, {"169.254.169.254", K::kLinkLocal}, {"169.254.0.1", K::kLinkLocal},
        {"224.0.0.1", K::kMulticast}, {"239.255.255.250", K::kMulticast}, {"240.0.0.1", K::kReserved},
        {"255.255.255.255", K::kReserved}, {"192.0.0.8", K::kReserved}, {"192.0.0.170", K::kReserved},
        {"192.0.2.1", K::kReserved}, {"192.31.196.1", K::kReserved}, {"192.52.193.1", K::kReserved},
        {"192.88.99.1", K::kReserved}, {"192.175.48.1", K::kReserved}, {"198.18.0.1", K::kReserved},
        {"198.19.255.255", K::kReserved}, {"198.20.0.1", K::kPublic}, {"198.51.100.7", K::kReserved},
        {"203.0.113.9", K::kReserved}, {"168.63.129.16", K::kReserved}, {"168.63.129.17", K::kPublic},
        {"8.8.8.8", K::kPublic}, {"1.1.1.1", K::kPublic}, {"93.184.216.34", K::kPublic},
        // IPv4 in the other forms a name lookup accepts
        {"127.1", K::kLoopback}, {"2130706433", K::kLoopback}, {"0x7f.0.0.1", K::kLoopback},
        {"0177.0.0.1", K::kLoopback}, {"0x7F000001", K::kLoopback}, {"10.1", K::kPrivate},
        {"192." "168.257", K::kPrivate}, {"127.0.0.1.", K::kLoopback}, {"3232235777", K::kPrivate},
        {"0xa9.0xfe.0xa9.0xfe", K::kLinkLocal}, {"134744072", K::kPublic},
        // IPv6
        {"::1", K::kLoopback}, {"[::1]", K::kLoopback}, {"0:0:0:0:0:0:0:1", K::kLoopback}, {"::", K::kUnspecified},
        {"[::]", K::kUnspecified}, {"::ffff:127.0.0.1", K::kLoopback}, {"[::ffff:127.0.0.1]", K::kLoopback},
        {"::ffff:7f00:1", K::kLoopback}, {"::FFFF:A9FE:A9FE", K::kLinkLocal}, {"[::ffff:169.254.169.254]", K::kLinkLocal},
        {"::ffff:10.0.0.1", K::kPrivate}, {"::ffff:8.8.8.8", K::kPublic}, {"::ffff:0:7f00:1", K::kLoopback},
        {"::ffff:0:a9fe:a9fe", K::kLinkLocal}, {"::127.0.0.1", K::kLoopback}, {"::10.0.0.1", K::kPrivate},
        {"::8.8.8.8", K::kPublic}, {"64:ff9b::a00:1", K::kPrivate}, {"64:ff9b::7f00:1", K::kLoopback},
        {"64:ff9b::169.254.169.254", K::kLinkLocal}, {"64:ff9b::808:808", K::kPublic}, {"64:ff9b:1::1", K::kPrivate},
        {"::ffff:168.63.129.16", K::kReserved}, {"2002:7f00:1::", K::kLoopback}, {"2002:c0a8:101::1", K::kPrivate},
        {"2002:a9fe:a9fe::1", K::kLinkLocal}, {"2002:808:808::1", K::kPublic}, {"2001::1", K::kReserved},
        {"2001:0:4136:e378:8000:63bf:3fff:fdd2", K::kReserved}, {"2001:1::1", K::kReserved}, {"2001:2::1", K::kReserved},
        {"2001:3::1", K::kReserved}, {"2001:4:112::1", K::kReserved}, {"2001:10::1", K::kReserved},
        {"2001:20::1", K::kReserved}, {"2001:30::1", K::kReserved}, {"2001:1ff:ffff::1", K::kReserved},
        {"2001:200::1", K::kPublic}, {"2001:db8::1", K::kReserved}, {"2620:4f:8000::1", K::kReserved},
        {"2620:4f:8001::1", K::kPublic}, {"3fff::1", K::kReserved}, {"3fff:1000::1", K::kPublic}, {"fc00::1", K::kPrivate},
        {"fd12:3456:789a::1", K::kPrivate}, {"fe80::1", K::kLinkLocal}, {"fe80::1%eth0", K::kLinkLocal},
        {"[fe80::1%25eth0]", K::kLinkLocal}, {"febf::1", K::kLinkLocal}, {"fec0::1", K::kPrivate},
        {"ff02::1", K::kMulticast}, {"ff0e::1", K::kMulticast}, {"100::1", K::kReserved}, {"100:0:0:1::1", K::kReserved},
        {"5f00::1", K::kReserved}, {"4000::1", K::kReserved}, {"1::", K::kReserved},
        {"2606:4700:4700::1111", K::kPublic}, {"2a00:1450:4001:80e::200e", K::kPublic}, {"2001:4860:4860::8888", K::kPublic},
        // names and broken addresses
        {"example.com", std::nullopt}, {"localhost", std::nullopt}, {"0x7f.example", std::nullopt},
        {"cafe.bad", std::nullopt}, {"1.2.3.4.5", std::nullopt}, {"256.1.1.1", std::nullopt},
        {"1.2.3.256", std::nullopt}, {"4294967296", std::nullopt}, {"08.0.0.1", std::nullopt}, {"", std::nullopt},
        {"::1::2", std::nullopt}, {"1:2:3:4:5:6:7:8:9", std::nullopt}, {"1:2:3:4:5:6:7", std::nullopt},
        {"12345::1", std::nullopt}, {"::ffff:127.0.0", std::nullopt}, {"[::1", std::nullopt}, {"1:", std::nullopt},
        {":1", std::nullopt}, {"1:::2", std::nullopt},
        // the IPv4 tail of an IPv6 address is read strictly, as inet_pton reads it
        {"::ffff:010.0.0.1", std::nullopt}, {"::ffff:10.0.0.01", std::nullopt}, {"::ffff:256.0.0.1", std::nullopt},
        {"::ffff:0x7f.0.0.1", std::nullopt}, {"::ffff:127.1", std::nullopt},
    };
    for (const Case& c : table) {
        const std::optional<AddressKind> got = kind_of(c.host);
        expect(got == c.want, "classifier: %s is %s, want %s", c.host, kind_text(got), kind_text(c.want));
    }
    const std::pair<const char*, bool> names[] = {
        {"localhost", true}, {"LocalHost", true}, {"localhost.", true}, {"a.localhost", true}, {"x.y.LOCALHOST.", true},
        {"notlocalhost", false}, {"localhost.example", false}, {"localhos", false}, {"", false}, {".localhost", false},
    };
    for (const auto& [name, want] : names) {
        expect(localhost_name(name) == want, "localhost_name(%s) want %d", name, want ? 1 : 0);
    }
    // socket addresses, as libcurl's callback and WinHTTP's connection info hand them over
    sockaddr_in v4{};
    v4.sin_family = AF_INET;
    v4.sin_addr.s_addr = htonl(0xA9FEA9FE);
    sockaddr_in6 v6{};
    v6.sin6_family = AF_INET6;
    v6.sin6_addr.s6_addr[15] = 1;
    const auto a4 = address_of(&v4, sizeof v4), a6 = address_of(&v6, sizeof v6), bad = address_of(&v4, 4);
    expect(a4 && a4->text() == "169.254.169.254" && address_kind(*a4) == AddressKind::kLinkLocal, "address_of: sockaddr_in");
    expect(a6 && a6->text() == "::1" && address_kind(*a6) == AddressKind::kLoopback, "address_of: sockaddr_in6");
    expect(!bad, "address_of: a sockaddr too short is no address");
    expect(std::string(address_kind_name(AddressKind::kUnspecified)) == "an unspecified address" &&
               std::string(address_kind_name(AddressKind::kShared)) == "a shared (carrier-grade NAT) network address" &&
               std::string(address_kind_name(AddressKind::kThisMachine)) == "an address of this machine",
           "address_kind_name: with its article");
    // pin texts: an IPv6 address in brackets wherever it stands for a host (URL, CONNECT target, WinHttpConnect)
    const std::pair<const char*, const char*> pins[] = {
        {"127.0.0.2", "127.0.0.2"}, {"::1", "[::1]"}, {"2606:4700:4700::1111", "[2606:4700:4700::1111]"},
        {"[2001:DB8:0:0:0:0:0:7]", "[2001:db8::7]"}, {"::ffff:127.0.0.1", "[::ffff:127.0.0.1]"},
    };
    for (const auto& [in, want] : pins) {
        const auto a = parse_host_address(in);
        expect(a && a->url_text() == want, "url_text(%s): %s, want %s", in, a ? a->url_text().c_str() : "none", want);
    }
    const auto six = parse_host_address("2606:4700:4700::1111"), four = parse_host_address("8.8.8.8");
    expect(six && four && pin_for_proxy({*six, *four}) == *four && pin_for_proxy({*six}) == *six,
           "pin_for_proxy: the first IPv4 address, else the first");
    expect(host_line("a.test", 80, false) == "a.test" && host_line("a.test", 443, true) == "a.test" &&
               host_line("a.test", 8080, false) == "a.test:8080" && host_line("a.test", 80, true) == "a.test:80",
           "host_line: the port only when it is not the scheme's");
    const std::pair<const char*, const char*> inner[] = {
        {"::ffff:93.184.216.34", "93.184.216.34"}, {"2002:5db8:d822::1", "93.184.216.34"},
        {"64:ff9b::5db8:d822", "93.184.216.34"}, {"2606:4700:4700::1111", ""},
    };
    for (const auto& [in, want] : inner) {
        const auto a = parse_host_address(in);
        const auto e = a ? embedded_ipv4(*a) : std::nullopt;
        expect(e ? e->text() == want : std::string_view(want).empty(), "embedded_ipv4(%s): %s, want %s", in,
               e ? e->text().c_str() : "none", want);
    }
}

void test_ascii() {
    struct Case {
        const char* host;
        const char* want;   // nullptr: no ASCII form
    };
    const Case table[] = {
        {"Example.COM", "Example.COM"},   // ASCII as it is
        {"xn--bcher-kva.de", "xn--bcher-kva.de"},
        {"b\xC3\xBC" "cher.de", "xn--bcher-kva.de"},
        {"\xEF\xBD\x8C\xEF\xBD\x8F\xEF\xBD\x83\xEF\xBD\x81\xEF\xBD\x8C\xEF\xBD\x88\xEF\xBD\x8F\xEF\xBD\x93\xEF\xBD\x94",
         "localhost"},   // fullwidth letters
        {"\xE2\x91\xA0\xE2\x93\xAA.\xE2\x93\xAA.\xE2\x93\xAA.\xE2\x91\xA0", "10.0.0.1"},   // circled digits
        {"\xEF\xBC\x91\xEF\xBC\x92\xEF\xBC\x97.0.0.1", "127.0.0.1"},                         // fullwidth digits
        {"LOCALHOST\xE3\x80\x82", "localhost."},                                            // ideographic full stop
        {"\xE2\x80\x8B" "example.com", "example.com"},                                       // zero-width space
        {"\xFF\xFE.example", nullptr},                                                       // not UTF-8
        {"b\xC3\xBC" "cher.de/x", nullptr},                                                  // more than a host
    };
    for (const Case& c : table) {
        const auto got = ascii_host(c.host);
        expect(c.want ? got == std::string(c.want) : !got, "ascii_host(%s): %s, want %s", c.host, got ? got->c_str() : "none",
               c.want ? c.want : "none");
    }
}

void test_guard() {
    LogLines logs;
    FetchConfig base;
    base.tests.public_addresses = "127.0.0.2";
    base.tests.hosts = {"evil.test=127.0.0.1", "pictures.test=127.0.0.2", "mixed.test=127.0.0.2,::1", "ghost.test=",
                      "slow.test=timeout"};
    base.log = logs.sink();
    const AddressGuard g(base);
    struct Case {
        const char* host;
        bool redirect;
        std::string want;   // empty: allowed
    };
    const std::string t = kTail;
    const Case table[] = {
        {"127.0.0.1", false, "127.0.0.1 is not a public address" + t},
        {"2130706433", false, "2130706433 is not a public address" + t},
        {"[::1]", false, "::1 is not a public address" + t},
        {"[::ffff:169.254.169.254]", true, "a redirect leads to ::ffff:169.254.169.254, not a public address" + t},
        {"0.0.0.0", false, "0.0.0.0 is not a public address" + t},
        {"10.1.2.3", true, "a redirect leads to 10.1.2.3, not a public address" + t},
        {"0x7f.1", true, "a redirect leads to 0x7f.1, not a public address" + t},
        {"168.63.129.16", false, "168.63.129.16 is not a public address" + t},
        {"localhost", false, "localhost names this machine, not a public address" + t},
        {"Api.LocalHost.", true, "a redirect leads to Api.LocalHost., which names this machine, not a public address" + t},
        {"evil.test", false, "evil.test does not lead to a public address" + t},
        {"evil.test", true, "a redirect leads to evil.test, which does not lead to a public address" + t},
        {"mixed.test", false, "mixed.test does not lead to a public address" + t},
        {"ghost.test", false, "ghost.test could not be resolved here (no address), so its addresses could not be checked" + t},
        {"ghost.test", true,
         "a redirect leads to ghost.test, which could not be resolved here (no address), so its addresses could not be checked" + t},
        {"slow.test", false, "slow.test could not be resolved here (no answer within 3 s), so its addresses could not be checked" + t},
        // spellings a request should not carry, or a proxy might read otherwise
        {"2130706434", false, "2130706434 is an IPv4 address in an unusual spelling (as four decimal numbers: 127.0.0.2)" + t},
        {"127.0.0.2.", false, "127.0.0.2. is an IPv4 address in an unusual spelling (as four decimal numbers: 127.0.0.2)" + t},
        {"1.2.3.256", false, "1.2.3.256 is neither a host name nor a valid IPv4 address" + t},
        {"08.0.0.1", true, "a redirect leads to 08.0.0.1, which is neither a host name nor a valid IPv4 address" + t},
        {"%31%32%37.0.0.1", false, "%31%32%37.0.0.1 holds characters a host name cannot have" + t},
        {"a b.test", false, "a b.test holds characters a host name cannot have" + t},
        {"[::1", false, "[::1 is not a valid IPv6 address" + t},
        {"", false, "the URL names no host" + t},
        // allowed
        {"pictures.test", false, ""},
        {"127.0.0.2", false, ""},
        {"8.8.8.8", false, ""},
        {"[2606:4700:4700::1111]", false, ""},
        {"a_b-c.test", false, ""},   // a name the guard's lookup does not know: looked up with lookup=false below
    };
    for (const Case& c : table) {
        const bool lookup = std::string_view(c.host) != "a_b-c.test";
        const auto r = g.check_host(c.host, c.redirect, lookup, 3000);
        const std::string got = r ? std::string() : r.error().message;
        expect(got == c.want, "check_host(%s%s): \"%s\", want \"%s\"", c.host, c.redirect ? ", redirect" : "", got.c_str(),
               c.want.c_str());
    }
    const auto pics = g.check_host("pictures.test", false, true, 3000);
    const auto unlooked = g.check_host("pictures.test", false, false, 3000);
    expect(pics && pics->size() == 1 && (*pics)[0].text() == "127.0.0.2", "check_host: a test name's addresses");
    expect(unlooked && unlooked->empty(), "check_host without the lookup: a name passes with no addresses");
    // the client learns that a host does not lead to a public address; the log, which address and its kind
    expect(logs.has("evil.test", "127.0.0.1, a loopback address") && logs.has("mixed.test", "::1, a loopback address") &&
               logs.has("168.63.129.16", "a reserved address") && logs.has("::ffff:169.254.169.254", "a link-local address"),
           "check_host: the refused address and its kind are written to the log");
    FetchConfig open = base;
    open.allow_private = true;
    expect(g.active() && !AddressGuard(open).active(), "AddressGuard: active unless every address is allowed");
    // the system's resolver, with its time limit: localhost is loopback on both systems
    const auto local = lookup_host("localhost", 5000);
    bool all_loopback = local && !local->empty();
    if (local)
        for (const IpAddress& a : *local) all_loopback = all_loopback && address_kind(a) == AddressKind::kLoopback;
    expect(all_loopback, "lookup_host(localhost): %zu addresses, all loopback", local ? local->size() : size_t{0});
}

void test_local() {
    // this machine's own addresses and on-link prefixes, given in place of the system's list
    FetchConfig base;
    base.log = [](std::string_view) {};
    base.tests.local = {"93.184.216.34/24", "2a00:1450:4001:80e::200e/64", "8.8.4.4/0", "fd00::5/64",
                      "2a00:1450:4001:900::5/128",   // a DHCPv6 address: the /64 around it is on the link all the same
                      "route 2a00:1450:4002::/48", "route 100.20.0.0/16",   // routes without a gateway
                      "route 64.0.0.0/2", "route 2000::/3"};                // catch-all routes of a VPN: too wide
    const AddressGuard g(base);
    using K = AddressKind;
    const std::pair<const char*, K> table[] = {
        {"93.184.216.34", K::kThisMachine},  {"93.184.216.1", K::kLocalNetwork}, {"93.184.217.1", K::kPublic},
        {"::ffff:93.184.216.34", K::kThisMachine}, {"2002:5db8:d822::1", K::kThisMachine},   // the IPv4 address inside
        {"::ffff:93.184.216.9", K::kLocalNetwork}, {"2a00:1450:4001:80e::200e", K::kThisMachine},
        {"2a00:1450:4001:80e::1", K::kLocalNetwork}, {"2a00:1450:4001:80f::1", K::kPublic},
        {"8.8.4.4", K::kThisMachine}, {"8.8.4.5", K::kPublic},   // a prefix of 0 bits counts as the address alone
        {"127.0.0.1", K::kLoopback}, {"fd00::9", K::kPrivate},  // the registries' kind comes first
        {"2a00:1450:4001:900::5", K::kThisMachine}, {"2a00:1450:4001:900::9", K::kLocalNetwork},
        {"2a00:1450:4001:901::1", K::kPublic}, {"2a00:1450:4002:7::1", K::kLocalNetwork},
        {"2a00:1450:4002::", K::kLocalNetwork},   // a route's own address is on the link, not this machine
        {"2a00:1450:4003::1", K::kPublic}, {"100.20.3.4", K::kLocalNetwork}, {"100.21.0.1", K::kPublic},
        {"64.1.2.3", K::kPublic}, {"2a01::1", K::kPublic},
    };
    for (const auto& [in, want] : table) {
        const auto a = parse_host_address(in);
        const K got = a ? g.kind(*a) : K::kReserved;
        expect(a && got == want, "kind(%s) with this machine's list: %s, want %s", in, address_kind_name(got), address_kind_name(want));
    }
    const auto own = g.check_host("93.184.216.34", false, true, 1000), link = g.check_host("[2a00:1450:4001:80e::1]", true, true, 1000);
    expect(!own && own.error().message == std::string("93.184.216.34 is not a public address") + kTail,
           "check_host: this machine's address: %s", own ? "allowed" : own.error().message.c_str());
    expect(!link && link.error().message == std::string("a redirect leads to 2a00:1450:4001:80e::1, not a public address") + kTail,
           "check_host: an address on the local network: %s", link ? "allowed" : link.error().message.c_str());
    // no list at all (the system gave none): no address counts as public, and the log says why
    LogLines logs;
    FetchConfig none = base;
    none.tests.local = {"unavailable"};
    none.log = logs.sink();
    const AddressGuard blind(none);
    const auto eight = parse_host_address("8.8.8.8");
    const auto refused = blind.check_host("8.8.8.8", false, true, 1000);
    expect(eight && blind.kind(*eight) == K::kUnverified && blind.kind(*parse_host_address("127.0.0.1")) == K::kLoopback,
           "kind without this machine's list: a public address is unverified");
    expect(!refused && refused.error().message == std::string("8.8.8.8 is not a public address") + kTail &&
               logs.has("8.8.8.8", "network list is unavailable"),
           "check_host without this machine's list: refused (%s)", refused ? "allowed" : refused.error().message.c_str());
    // that refusal passes when the list comes back, so it is not kept as the URL's answer; a private address's is
    bool passes = false, loop_passes = true;
    const auto again = blind.check_host("8.8.8.8", false, true, 1000, &passes);
    const auto loop = blind.check_host("127.0.0.1", false, true, 1000, &loop_passes);
    expect(!again && passes && !loop && !loop_passes,
           "check_host without this machine's list: the refusal of a public address is transient (%d), of 127.0.0.1 not (%d)",
           passes ? 1 : 0, loop_passes ? 1 : 0);
    // the cache of the list: a failed read is not kept, a good one is for its refresh time, an old one not for ever
    int reads = 0;
    bool failing = true;
    const NetworkCache::Source source = [&]() -> std::optional<std::vector<LocalNetwork>> {
        ++reads;
        if (failing) return std::nullopt;
        return std::vector<LocalNetwork>{{*parse_host_address("93.184.216.34"), 24, false}, {*parse_host_address("10.0.0.1"), 8, false}};
    };
    NetworkCache cache(source);
    const auto first = cache.get();
    failing = false;
    const auto second = cache.get(), third = cache.get();
    expect(!first && second && second->size() == 1 && third == second && reads == 2,
           "NetworkCache: a failed read is not kept (none), the next call reads again, the list kept (%d reads)", reads);
    NetworkCache brief(source, std::chrono::milliseconds(0), std::chrono::milliseconds(0));
    const auto good = brief.get();
    failing = true;
    const auto after = brief.get();
    expect(good && !after, "NetworkCache: a list older than its limit is not used when reading again fails");
    // the system's own list: there is one with routes, and no interface address in it is public to the guard
    const auto nets = local_networks();
    FetchConfig plain;
    plain.log = [](std::string_view) {};
    const AddressGuard sys(plain);
    bool none_public = nets && !nets->empty();
    size_t routes = 0;
    std::string seen;
    if (nets)
        for (const LocalNetwork& n : *nets) {
            routes += n.route ? 1 : 0;
            if (n.route) continue;
            none_public = none_public && sys.kind(n.address) != AddressKind::kPublic;
            if (sys.kind(n.address) == AddressKind::kPublic) seen += " " + n.address.text();
        }
    expect(none_public, "local_networks: %zu entries, no interface address public to the guard%s", nets ? nets->size() : size_t{0},
           seen.c_str());
    expect(routes > 0, "local_networks: %zu routes without a gateway among them", routes);
    // forms of one address, as sockets report them, and a WinHTTP proxy list
    const auto mapped = parse_host_address("::ffff:127.0.0.1"), lo = parse_host_address("127.0.0.1"),
               six = parse_host_address("2002:7f00:1::"), v6lo = parse_host_address("::1"), ten = parse_host_address("10.0.0.2");
    expect(unmapped(*mapped) == *lo && unmapped(*lo) == *lo && unmapped(*six) == *six, "unmapped: ::ffff:a.b.c.d is a.b.c.d");
    expect(proxy_list_has("127.0.0.1:8080", *mapped, 1000) && proxy_list_has("http=10.9.9.9:1;https=[::1]:3128", *v6lo, 1000) &&
               proxy_list_has("http://[::ffff:127.0.0.1]:3128", *lo, 1000) && proxy_list_has("localhost:3128", *lo, 3000) &&
               !proxy_list_has("10.0.0.1:80 127.0.0.2:81", *ten, 1000) && !proxy_list_has("", *lo, 1000),
           "proxy_list_has: entries with schemes, brackets and names, compared unmapped");
}

void test_proxy() {
    struct Case {
        std::map<std::string, std::string> env;
        const char* scheme;
        const char* host;
        const char* want;
    };
    const std::string p = "http://proxy.test:3128";
    const Case table[] = {
        {{}, "http", "example.com", ""},
        {{{"http_proxy", p}}, "http", "example.com", "http://proxy.test:3128"},
        {{{"http_proxy", p}}, "https", "example.com", ""},
        {{{"HTTP_PROXY", p}}, "http", "example.com", ""},   // never the uppercase name for http
        {{{"https_proxy", p}}, "https", "example.com", "http://proxy.test:3128"},
        {{{"HTTPS_PROXY", p}}, "https", "example.com", "http://proxy.test:3128"},
        {{{"https_proxy", "a"}, {"HTTPS_PROXY", "b"}}, "https", "example.com", "a"},
        {{{"all_proxy", "socks5h://s:1080"}}, "http", "example.com", "socks5h://s:1080"},
        {{{"ALL_PROXY", "socks5h://s:1080"}}, "https", "example.com", "socks5h://s:1080"},
        {{{"http_proxy", ""}, {"all_proxy", "a"}}, "http", "example.com", "a"},   // empty is unset, as curl_getenv
        {{{"http_proxy", "h"}, {"all_proxy", "a"}}, "http", "example.com", "h"},
        {{{"http_proxy", p}, {"no_proxy", "*"}}, "http", "example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", "example.com"}}, "http", "example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", "example.com"}}, "http", "www.Example.COM", ""},
        {{{"http_proxy", p}, {"no_proxy", "example.com"}}, "http", "example.com.", ""},
        {{{"http_proxy", p}, {"no_proxy", "example.com"}}, "http", "notexample.com", "http://proxy.test:3128"},
        {{{"http_proxy", p}, {"no_proxy", ".example.com"}}, "http", "example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", "a.test, example.com"}}, "http", "x.example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", "a.test example.com"}}, "http", "x.example.com", "http://proxy.test:3128"},
        {{{"http_proxy", p}, {"NO_PROXY", "example.com"}}, "http", "example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", ""}, {"NO_PROXY", "example.com"}}, "http", "example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", "10.0.0.0/8,192." "168.1.1"}}, "http", "10.2.3.4", ""},
        {{{"http_proxy", p}, {"no_proxy", "10.0.0.0/8,192." "168.1.1"}}, "http", "192." "168.1.1", ""},
        {{{"http_proxy", p}, {"no_proxy", "10.0.0.0/8,192." "168.1.1"}}, "http", "192." "168.1.2", "http://proxy.test:3128"},
        {{{"http_proxy", p}, {"no_proxy", "::1"}}, "http", "[::1]", ""},
        {{{"http_proxy", p}, {"no_proxy", "fd00::/8"}}, "http", "[fd12::1]", ""},
        {{{"http_proxy", p}, {"no_proxy", "fd00::/8"}}, "http", "[fe80::1]", "http://proxy.test:3128"},
    };
    for (const Case& c : table) {
        const std::string got = proxy_for(c.scheme, c.host, [&](const char* name) -> const char* {
            const auto it = c.env.find(name);
            return it == c.env.end() ? nullptr : it->second.c_str();
        });
        std::string env;
        for (const auto& [k, v] : c.env) env += k + "=" + v + " ";
        expect(got == c.want, "proxy_for(%s, %s) with %s: \"%s\", want \"%s\"", c.scheme, c.host, env.c_str(), got.c_str(), c.want);
    }
}

void test_redirect() {
    struct Case {
        const char* base;
        const char* location;
        std::optional<std::string> want;
    };
    const char* b = "http://a.test:8080/dir/pic.png?x=1";
    const Case table[] = {
        {b, "/photo.jpg", "http://a.test:8080/photo.jpg"},
        {b, "other.png", "http://a.test:8080/dir/other.png"},
        {b, "../up.png", "http://a.test:8080/up.png"},
        {b, "../../../up.png", "http://a.test:8080/up.png"},
        {b, "./same.png?q", "http://a.test:8080/dir/same.png?q"},
        {b, "?y=2", "http://a.test:8080/dir/pic.png?y=2"},
        {b, "", "http://a.test:8080/dir/pic.png?x=1"},
        {b, "//b.test/x", "http://b.test/x"},
        {b, "https://c.test/y#frag", "https://c.test/y"},
        {b, "ftp://127.0.0.1/a.png", "ftp://127.0.0.1/a.png"},   // the scheme rules are the caller's
        {b, "  /sp.png ", "http://a.test:8080/sp.png"},
        {b, "/a/b/../c/./d.png", "http://a.test:8080/a/c/d.png"},
        {b, "x.png#f", "http://a.test:8080/dir/x.png"},
        {"http://a.test", "pic.png", "http://a.test/pic.png"},
        {"HTTPS://A.test/p", "/q", "https://A.test/q"},
        {"http://[::1]:81/a/b", "c", "http://[::1]:81/a/c"},
        {"ftp://x/", "/y", std::nullopt},
        {"http:///nohost", "/y", std::nullopt},
    };
    for (const Case& c : table) {
        const std::optional<std::string> got = resolve_redirect(c.base, c.location);
        expect(got == c.want, "resolve_redirect(%s, \"%s\"): %s, want %s", c.base, c.location, got ? got->c_str() : "none",
               c.want ? c.want->c_str() : "none");
    }
}

}  // namespace

void test_rules() {
    Section s{"rules", "addresses, names, the guard, networks, proxies, redirects"};
    test_classifier();
    test_ascii();
    test_guard();
    test_local();
    test_proxy();
    test_redirect();
}

}  // namespace nibbler::media::test
