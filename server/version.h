// version.h - the server's version, from the project's version in the root CMakeLists.txt.
#pragma once

#include <string_view>

namespace nibbler {

inline constexpr std::string_view kVersion = NIBBLER_VERSION;

}  // namespace nibbler
