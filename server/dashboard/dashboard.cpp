// dashboard.cpp - gives out the bytes of the page the build has made an array of (embed.cmake).
#include "server/dashboard/dashboard.h"

#include "dashboard_html.h"

namespace nibbler {

std::string_view dashboard_page() noexcept {
    return {reinterpret_cast<const char*>(kDashboardHtml), sizeof kDashboardHtml};
}

}  // namespace nibbler
