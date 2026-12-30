// dashboard.h - the page at / and /dashboard, compiled into the program (dashboard.html is its source).
#pragma once

#include <string_view>

namespace nibbler {

// The whole page: one HTML file in UTF-8 that loads nothing else. A constant; any thread.
std::string_view dashboard_page() noexcept;

// The Content-Security-Policy to send with it: only the page's own script and styles run, and it talks to this server
// only.
inline constexpr std::string_view kDashboardPolicy =
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

}  // namespace nibbler
