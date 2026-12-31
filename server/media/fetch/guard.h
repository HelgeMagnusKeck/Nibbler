// guard.h - which addresses the fetcher may connect to. A client that sends a picture's URL makes the server open a
// connection; without a rule it could point the server at the machine itself (a local admin page), at the local network,
// or at a cloud's metadata service, and read the answer back. So the fetcher connects to public addresses only, on
// every redirect hop, unless FetchConfig::allow_private.
//
// "Public" is decided on addresses, never on spellings: first by the registries (address.h), then by this machine's own
// networks, which are not public for this server even when they are globally routable (a router's page in our own /64):
// its interface addresses, the on-link prefix of each, the /64 around each IPv6 address, and the routes the system sends
// without a gateway. While the system gives no list of them, no address counts as public. Every hop's host is first
// brought to the form the request will carry, and a host that cannot be is refused.
//
// Where the check is made, before a hop's request:
// - Linux, direct: libcurl shows every address it is about to connect to, after its own name lookup. A name that
//   resolves to 127.0.0.1, or to another address on a second lookup, gains nothing.
// - Windows, direct: WinHTTP has no such place, so the name is looked up here, every address is checked, and the request
//   is held to a checked address. The address connected to is read back afterwards.
// - Through a proxy, on both: the proxy is the choice of the machine's owner, so its own address is not checked. The
//   URL's host is looked up here and every address must be public; a name that does not resolve here is refused, since
//   the proxy might resolve it to anything. The proxy is then held to a checked address where the protocol lets it:
//   plain http by the address in the request line, https on Linux by the CONNECT or SOCKS target. WinHTTP names the
//   URL's host in its CONNECT and cannot be told otherwise, so through a Windows proxy https rests on the check here and
//   on the proxy. A proxy that reaches private places by public-looking names must refuse them itself.
//
// What no check here can see: this machine's public address when it belongs to a router, which may answer its own pages
// on it; internal networks with global addresses behind a router; and NAT64 with a network's own prefix.
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/result.h"
#include "server/media/fetch/address.h"
#include "server/media/fetch/fetcher.h"
#include "server/media/fetch/network.h"

namespace nibbler::media {

// The networks the guard compares with: a source's list (local_networks() for the system's), its public entries only
// (the others are refused by their kind already), read again when older than `refresh`. A failed read is not kept: the
// next call reads again, and meanwhile the last list is used until it is older than `stale`, then none. Any thread.
class NetworkCache {
public:
    using Source = std::function<std::optional<std::vector<LocalNetwork>>()>;
    explicit NetworkCache(Source source, std::chrono::milliseconds refresh = std::chrono::seconds(5),
                          std::chrono::milliseconds stale = std::chrono::seconds(60));
    // The list, or null when there is none to go by.
    std::shared_ptr<const std::vector<LocalNetwork>> get();
    static NetworkCache& system();

private:
    Source source_;
    std::chrono::milliseconds refresh_, stale_;
    std::mutex mu_;
    std::shared_ptr<const std::vector<LocalNetwork>> kept_;
    std::chrono::steady_clock::time_point read_at_;   // of the list kept
};

// The addresses of a name, waiting at most timeout_ms: the system's resolver runs on a thread of its own, so one that
// hangs costs the wait and no more. At most 32 lookups are pending at once. The error says no address, no answer in
// time or too many pending; `transient` (when given) says whether the same lookup may answer later (all but "no
// address"). `resolver` stands in for the system's in tests. Any thread.
using Resolver = std::function<std::optional<std::vector<IpAddress>>(const std::string&)>;
Result<std::vector<IpAddress>> lookup_host(std::string_view host, uint32_t timeout_ms, bool* transient = nullptr,
                                           const Resolver& resolver = {});

// Whether `to` is an address of a proxy in a WinHTTP proxy list ("[scheme=][scheme://]host[:port]" entries between ';'
// or blanks; a name is looked up within timeout_ms).
bool proxy_list_has(std::string_view list, const IpAddress& to, uint32_t timeout_ms);

// The checked address a proxied hop is held to: the first IPv4 address (a proxy reaches IPv4 more surely), else the
// first. `checked` is not empty.
const IpAddress& pin_for_proxy(const std::vector<IpAddress>& checked) noexcept;

// The rule as one fetcher applies it. Any thread.
class AddressGuard {
public:
    explicit AddressGuard(const FetchConfig& config);

    bool active() const noexcept { return active_; }   // false: every address is allowed

    // What an address is, with this machine's networks taken into account.
    AddressKind kind(const IpAddress& a) const;

    // Before a hop's request, `host` in its ASCII form (ascii_host): its spelling, then a localhost name or an address in
    // any spelling; then, with `lookup`, a name's addresses within timeout_ms: at least one, every one public. Gives the
    // addresses (for an address, itself; none for a name that was not looked up), or the sentence that refuses the hop.
    // `transient` (when given) is set when the refusal may not hold for long.
    Result<std::vector<IpAddress>> check_host(std::string_view host, bool redirect, bool lookup, uint32_t timeout_ms,
                                              bool* transient = nullptr) const;

    // The sentence for a connection to the address `host` led to. The address and its kind go to the log, with `note`
    // when there is one.
    std::string refusal(std::string_view host, const IpAddress& address, bool redirect, std::string_view note = {}) const;

    // What the tests say `host` resolves to, or null; and the address they hold every request to.
    const std::vector<IpAddress>* test_addresses(std::string_view host) const noexcept;
    const std::optional<IpAddress>& test_pin() const noexcept { return test_pin_; }

private:
    struct TestHost {
        std::string name;
        std::vector<IpAddress> addresses;
        bool timeout = false;
    };
    void log(const std::string& line) const;

    bool active_ = true;
    std::vector<IpAddress> test_public_;
    std::optional<IpAddress> test_pin_;
    std::vector<TestHost> test_hosts_;
    std::shared_ptr<const std::vector<LocalNetwork>> test_local_;   // null: the system's list
    bool test_unavailable_ = false;
    std::function<void(std::string_view)> log_;
};

}  // namespace nibbler::media
