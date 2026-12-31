// guard.h - who may use the server. With a key: whoever has it. Without one the server trusts this computer and its
// network, but not the web pages open in a browser on it: a page can send requests to any address, and through DNS
// rebinding even read the answers, so the names in Host and Origin are checked.
#pragma once

#include <optional>
#include <set>
#include <string>
#include <string_view>

#include "server/api/problem.h"
#include "server/settings.h"

namespace nibbler::api {

class Guard {
public:
    // The names under which this computer is known: loopback, `host`, and `computer_names`.
    Guard(const Settings& settings, const std::vector<std::string>& computer_names);

    // Whether the request carries the key, if there is one: "Authorization: Bearer <key>" or "x-api-key: <key>".
    std::optional<Problem> check_key(const http::Request&) const;
    // Whether the Host header is a name of this computer or an IP address.
    std::optional<Problem> check_host(const http::Request&) const;
    // Whether the web page that sent the request may use the server and read its answers; false also for a program,
    // which names no page.
    bool page_allowed(const http::Request&) const;
    // For routes that do something: a web page must be one of this server's own, one on this computer, or trusted by
    // the settings, and it must send JSON (what a page can send anywhere without asking is not JSON).
    std::optional<Problem> check_page(const http::Request&) const;
    // For routes that load and unload models: without a key only from this computer, and not through a proxy on it.
    std::optional<Problem> check_near(const http::Request&) const;

private:
    bool own_name(std::string_view name) const;
    const Settings& settings_;
    std::set<std::string, std::less<>> names_;
};

}  // namespace nibbler::api
