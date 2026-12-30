// network.h - what the operating system knows about names and networks: this machine's own addresses and links, name
// lookups, and international host names. network_windows.cpp and network_linux.cpp.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "server/media/fetch/address.h"

namespace nibbler::media {

// One of this machine's networks: an interface address with the length of its on-link prefix, or (route) a prefix the
// system sends to without a gateway.
struct LocalNetwork {
    IpAddress address;
    int prefix_bits = 0;
    bool route = false;
};
// As the system lists them now. nullopt when it gives no list.
std::optional<std::vector<LocalNetwork>> local_networks();

// The addresses the system's resolver gives a name, each once. nullopt: none. Waits as long as the resolver does;
// lookup_host() in guard.h has a limit.
std::optional<std::vector<IpAddress>> resolve_name(const std::string& host);

// A host name in the ASCII form a request carries: an international name (UTF-8) converted by the system's IDNA rules,
// which also map look-alikes to what they look like (fullwidth letters spelling "localhost", circled digits spelling
// "10.0.0.1"). An ASCII host comes back as it is. nullopt: it has no ASCII form.
std::optional<std::string> ascii_host(std::string_view host);

}  // namespace nibbler::media
