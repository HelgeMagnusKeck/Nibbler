// guard.cpp - the address rule (guard.h): the list of this machine's networks, name lookups with a time limit, and the
// sentences that refuse a host.
#include "server/media/fetch/guard.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <format>
#include <thread>
#include <utility>

#include "server/media/text.h"

namespace nibbler::media {

namespace {

std::string with_tail(std::string sentence) { return sentence + "; --image-fetch-private allows it"; }

// Letters, digits, '-', '_' and '.': what a host name (or an IPv4 address) can hold. Anything else, a '%' that a
// proxy would decode, a blank, a byte over 0x7F left after the ASCII conversion, is refused before a proxy sees it.
bool name_chars(std::string_view host) {
    for (const char c : host)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.'))
            return false;
    return true;
}

// The last label is a number (all digits, or 0x and hex digits): the host is meant as an IPv4 address, as URL
// parsers read it (WHATWG "ends in a number"), never as a name; one that does not parse is no valid host.
bool ends_in_number(std::string_view host) {
    if (!host.empty() && host.back() == '.') host.remove_suffix(1);
    const size_t dot = host.rfind('.');
    std::string_view last = dot == std::string_view::npos ? host : host.substr(dot + 1);
    if (last.empty()) return false;
    if (last.size() >= 2 && last[0] == '0' && lower(last[1]) == 'x') {
        last.remove_prefix(2);
        return std::all_of(last.begin(), last.end(), [](char c) {
            const char l = lower(c);
            return (l >= '0' && l <= '9') || (l >= 'a' && l <= 'f');
        });
    }
    return std::all_of(last.begin(), last.end(), [](char c) { return c >= '0' && c <= '9'; });
}

// The bits an on-link prefix or route must have at least to count as one: a real link is never wider, and a
// misreported prefix of a few bits, or a VPN's catch-all routes (0.0.0.0/1, 2000::/3), would make most of the
// internet "this machine's network". An interface address with a shorter prefix counts as the address alone.
constexpr int kMinLinkBits4 = 8, kMinLinkBits6 = 32;

// The /64 around an IPv6 address of this machine is on its link whatever prefix the address came with (DHCPv6 gives
// a /128; the router announces the /64 as a route only).
constexpr int kLinkBits6 = 64;

}  // namespace

NetworkCache::NetworkCache(Source source, std::chrono::milliseconds refresh, std::chrono::milliseconds stale)
    : source_(std::move(source)), refresh_(refresh), stale_(stale) {}

std::shared_ptr<const std::vector<LocalNetwork>> NetworkCache::get() {
    std::lock_guard lock(mu_);
    const auto now = std::chrono::steady_clock::now();
    if (kept_ && now - read_at_ < refresh_) return kept_;
    if (auto fresh = source_ ? source_() : std::nullopt) {
        std::vector<LocalNetwork> pub;
        for (const LocalNetwork& n : *fresh)
            if (address_kind(n.address) == AddressKind::kPublic) pub.push_back(n);
        kept_ = std::make_shared<const std::vector<LocalNetwork>>(std::move(pub));
        read_at_ = now;
    } else if (kept_ && now - read_at_ >= stale_) {
        kept_.reset();   // failing for long: an old list may lack an address this machine has now
    }
    return kept_;
}

NetworkCache& NetworkCache::system() {
    static NetworkCache cache([] { return local_networks(); });
    return cache;
}

Result<std::vector<IpAddress>> lookup_host(std::string_view host, uint32_t timeout_ms, bool* transient,
                                           const Resolver& resolver) {
    if (transient) *transient = true;   // every way out but "no address"
    // Lookups that outlive their wait keep their threads until the resolver answers; a resolver that hangs on every
    // name would otherwise gather threads without end.
    static std::atomic<int> pending{0};
    constexpr int kMaxPending = 32;
    if (pending.fetch_add(1) >= kMaxPending) {
        pending.fetch_sub(1);
        return fail("too many name lookups are waiting on a slow name server");
    }
    struct State {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::optional<std::vector<IpAddress>> found;
    };
    std::shared_ptr<State> st;
    try {
        st = std::make_shared<State>();
        // Detached: a lookup that outlives the wait ends on its own; the state it writes stays alive with it.
        std::thread([st, name = std::string(host), resolver] {
            std::optional<std::vector<IpAddress>> found;
            try {
                found = resolver ? resolver(name) : resolve_name(name);
            } catch (...) {   // nothing may leave the thread (that would end the server); no answer instead
            }
            {
                std::lock_guard lock(st->mu);
                st->found = std::move(found);
                st->done = true;
            }
            st->cv.notify_one();
            pending.fetch_sub(1);
        }).detach();
    } catch (const std::exception&) {   // no thread to be had (std::system_error), or no memory for its state
        pending.fetch_sub(1);
        return fail("the lookup could not be started");
    }
    std::unique_lock lock(st->mu);
    if (!st->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return st->done; }))
        return fail("no answer within {} s", (timeout_ms + 999) / 1000);
    if (transient) *transient = false;
    if (!st->found || st->found->empty()) return fail("no address");
    return std::move(*st->found);
}

bool proxy_list_has(std::string_view list, const IpAddress& to, uint32_t timeout_ms) {
    const IpAddress want = unmapped(to);
    while (!list.empty()) {
        const size_t end = list.find_first_of("; \t");
        std::string_view entry = list.substr(0, end);
        list = end == std::string_view::npos ? std::string_view{} : list.substr(end + 1);
        if (const size_t eq = entry.find('='); eq != std::string_view::npos && entry.find_first_of(":/[") > eq)
            entry.remove_prefix(eq + 1);   // "https=proxy:8080"
        if (const size_t s = entry.find("://"); s != std::string_view::npos) entry.remove_prefix(s + 3);
        std::string_view host = entry;
        if (host.starts_with("[")) host = host.substr(0, host.find(']') + 1);
        else host = host.substr(0, host.find(':'));
        if (host.empty()) continue;
        if (const auto a = parse_host_address(host)) {
            if (unmapped(*a) == want) return true;
        } else if (const auto r = lookup_host(host, timeout_ms)) {
            for (const IpAddress& x : *r)
                if (unmapped(x) == want) return true;
        }
    }
    return false;
}

const IpAddress& pin_for_proxy(const std::vector<IpAddress>& checked) noexcept {
    for (const IpAddress& a : checked)
        if (a.size == 4) return a;
    return checked.front();
}

AddressGuard::AddressGuard(const FetchConfig& config) : active_(!config.allow_private), log_(config.log) {
    const FetchConfig::Tests& tests = config.tests;
    const auto each = [](std::string_view list, auto&& take) {   // comma-separated entries
        while (!list.empty()) {
            const size_t comma = list.find(',');
            take(list.substr(0, comma));
            if (comma == std::string_view::npos) break;
            list.remove_prefix(comma + 1);
        }
    };
    each(tests.public_addresses, [&](std::string_view e) {
        if (const auto a = parse_host_address(e)) test_public_.push_back(*a);
    });
    if (!tests.pin.empty()) test_pin_ = parse_host_address(tests.pin);
    for (const std::string& entry : tests.hosts) {
        const size_t eq = entry.find('=');
        if (eq == std::string::npos) continue;
        TestHost t{entry.substr(0, eq), {}, entry.substr(eq + 1) == "timeout"};
        if (!t.timeout)
            each(std::string_view(entry).substr(eq + 1), [&](std::string_view e) {
                if (const auto a = parse_host_address(e)) t.addresses.push_back(*a);
            });
        test_hosts_.push_back(std::move(t));
    }
    if (tests.local.empty()) return;
    std::vector<LocalNetwork> networks;
    for (const std::string& entry : tests.local) {
        if (entry == "unavailable") test_unavailable_ = true;
        std::string_view e = entry;
        const bool route = e.starts_with("route ");
        if (route) e.remove_prefix(6);
        const size_t slash = e.find('/');
        const auto a = parse_host_address(e.substr(0, slash));
        if (!a) continue;
        int bits = a->size * 8;
        if (slash != std::string_view::npos) bits = std::atoi(std::string(e.substr(slash + 1)).c_str());
        networks.push_back({*a, bits, route});
    }
    test_local_ = std::make_shared<const std::vector<LocalNetwork>>(std::move(networks));
}

void AddressGuard::log(const std::string& line) const {
    if (log_) log_(line);
    else std::fprintf(stderr, "nibbler: %s\n", line.c_str());
}

AddressKind AddressGuard::kind(const IpAddress& a) const {
    const bool test_public = std::find(test_public_.begin(), test_public_.end(), a) != test_public_.end();
    const AddressKind k = test_public ? AddressKind::kPublic : address_kind(a);
    if (k != AddressKind::kPublic) return k;
    const std::shared_ptr<const std::vector<LocalNetwork>> nets =
        test_unavailable_ ? nullptr : test_local_ ? test_local_ : NetworkCache::system().get();
    if (!nets) return AddressKind::kUnverified;   // no list: a public address cannot be told from one of ours
    // the address, and the IPv4 address it carries (::ffff:<ours> and 2002:<ours>:: end at ours too)
    const std::optional<IpAddress> inner = embedded_ipv4(a);
    const IpAddress* forms[2] = {&a, inner ? &*inner : nullptr};
    for (const IpAddress* f : forms)
        for (const LocalNetwork& n : *nets)
            if (f && !n.route && n.address == *f) return AddressKind::kThisMachine;
    for (const IpAddress* f : forms) {
        if (!f) continue;
        for (const LocalNetwork& n : *nets) {
            const int min_bits = n.address.size == 4 ? kMinLinkBits4 : kMinLinkBits6;
            int bits = n.prefix_bits;
            if (!n.route && n.address.size == 16) bits = std::min(bits, kLinkBits6);
            if (n.address.size == f->size && bits >= min_bits && bits <= f->size * 8 && same_prefix(f->bytes, n.address.bytes, bits))
                return AddressKind::kLocalNetwork;
        }
    }
    return AddressKind::kPublic;
}

const std::vector<IpAddress>* AddressGuard::test_addresses(std::string_view host) const noexcept {
    for (const TestHost& t : test_hosts_)
        if (equal_ci(t.name, host) && !t.timeout) return &t.addresses;
    return nullptr;
}

std::string AddressGuard::refusal(std::string_view host, const IpAddress& address, bool redirect, std::string_view note) const {
    // One sentence whatever the kind: which kind of address a name has inside this network (link-local for a
    // metadata name, this machine, its /64) is not the client's to learn. The log has it, and the address.
    const char* what = address_kind_name(kind(address));
    const std::string shown(strip_brackets(host));
    const bool literal = parse_host_address(host).has_value();
    std::string s = redirect ? "a redirect leads to " + shown + (literal ? ", not a public address" : ", which does not lead to a public address")
                             : shown + (literal ? " is not a public address" : " does not lead to a public address");
    log("picture URL refused: " + shown + (redirect ? " (a redirect)" : "") + " -> " + address.text() + ", " + what +
        (note.empty() ? "" : "; " + std::string(note)));
    return with_tail(std::move(s));
}

Result<std::vector<IpAddress>> AddressGuard::check_host(std::string_view host, bool redirect, bool lookup,
                                                         uint32_t timeout_ms, bool* transient) const {
    if (transient) *transient = false;
    const std::string shown(strip_brackets(host));
    // "a redirect leads to <host>, which <does>" or "<host> <does>"
    const auto subject = [&](std::string_view does) {
        return redirect ? "a redirect leads to " + shown + ", which " + std::string(does) : shown + " " + std::string(does);
    };
    const auto refuse = [&](const std::string& sentence) {
        log("picture URL refused: " + sentence);
        return fail("{}", with_tail(sentence));
    };
    // A non-public address refuses the hop; one refused only because this machine's network list is missing (it may
    // come back at the next refresh) is not kept as the URL's answer.
    const auto refuse_address = [&](const IpAddress& a) {
        if (transient && kind(a) == AddressKind::kUnverified) *transient = true;
        return std::unexpected(Error{refusal(host, a, redirect)});
    };
    if (host.empty()) return refuse(redirect ? "a redirect leads to a URL without a host" : "the URL names no host");
    if (host.front() == '[' || host.find(':') != std::string_view::npos) {
        if (!parse_host_address(host)) return refuse(subject("is not a valid IPv6 address"));
    } else if (!name_chars(host)) {
        return refuse(subject("holds characters a host name cannot have"));
    }
    if (localhost_name(host)) return refuse(subject("names this machine, not a public address"));
    if (const auto a = parse_host_address(host)) {
        if (kind(*a) != AddressKind::kPublic) return refuse_address(*a);
        // Spelled otherwise than a.b.c.d, the same text can mean another address to a proxy that reads it ("010" is
        // 8 to inet_aton and 10 to others); libcurl rewrites it to a.b.c.d before a proxy sees it, WinHTTP does not.
        if (a->size == 4 && host != a->text())
            return refuse(subject("is an IPv4 address in an unusual spelling (as four decimal numbers: " + a->text() + ")"));
        return std::vector<IpAddress>{*a};
    }
    if (ends_in_number(host)) return refuse(subject("is neither a host name nor a valid IPv4 address"));
    if (!lookup) return std::vector<IpAddress>{};
    // A name: its addresses as this machine resolves them. Every one must be public (a connection may go to any of
    // them, and a proxy resolves the name again); and there must be one, or nothing is known of where it leads.
    std::vector<IpAddress> found;
    std::string why;
    const auto t = std::find_if(test_hosts_.begin(), test_hosts_.end(), [&](const TestHost& x) { return equal_ci(x.name, host); });
    bool passing = false;   // a refusal that may not hold for long: not kept as the URL's answer
    if (t != test_hosts_.end()) {
        if (t->timeout) {
            why = std::format("no answer within {} s", (timeout_ms + 999) / 1000);
            passing = true;
        } else {
            found = t->addresses;
        }
    } else if (auto r = lookup_host(host, timeout_ms, &passing)) {
        found = std::move(*r);
    } else {
        why = std::move(r.error().message);
    }
    if (transient) *transient = found.empty() && passing;
    if (found.empty()) {
        if (why.empty()) why = "no address";
        return refuse(subject("could not be resolved here (" + why + "), so its addresses could not be checked"));
    }
    for (const IpAddress& a : found)
        if (kind(a) != AddressKind::kPublic) return refuse_address(a);
    return found;
}

}  // namespace nibbler::media
