// url.h - the parts of HTTP the fetcher decides itself: where a redirect leads, the Host line, and which proxy the
// environment names. Pure functions, any thread.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace nibbler::media {

// A redirect's Location made absolute against the URL it came from (RFC 3986 section 5.2), without a fragment. nullopt
// when `base` is no absolute http(s) URL. Which schemes may be followed is the caller's rule.
std::optional<std::string> resolve_redirect(std::string_view base, std::string_view location);

// The Host line's value: the port is left out when it is the scheme's own.
std::string host_line(std::string_view host, uint16_t port, bool https);

// The proxy libcurl would take from the environment for a URL, by its rules: no_proxy (or NO_PROXY) first, "*" or a
// list of names, domains (".example.com", or "example.com" with its subdomains), addresses and address/bits ranges with
// commas between them; then <scheme>_proxy (for https also HTTPS_PROXY; for http only the lower-case name, because a
// CGI request header can set HTTP_PROXY), then all_proxy, ALL_PROXY. Empty: no proxy. `getenv` is the environment.
using GetEnv = std::function<const char*(const char*)>;
std::string proxy_for(std::string_view scheme, std::string_view host, const GetEnv& getenv);

}  // namespace nibbler::media
