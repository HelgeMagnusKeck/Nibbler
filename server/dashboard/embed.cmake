# Turns the page (dashboard.html) into a C++ header with its bytes, so that the server needs no file beside it.
#
#   cmake -DIN=<html> -DOUT=<header> -P embed.cmake
#
# An array of bytes, because a compiler may limit the length of a string literal.
if(NOT IN OR NOT OUT)
    message(FATAL_ERROR "embed.cmake: set IN and OUT")
endif()
file(READ "${IN}" hex HEX)
string(REPEAT "[0-9a-f]" 64 line)   # 32 bytes a line
string(REGEX REPLACE "(${line})" "\\1\n" hex "${hex}")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," hex "${hex}")
file(WRITE "${OUT}.tmp"
"// Generated from server/dashboard/dashboard.html: change that file, not this one.
#pragma once

namespace nibbler {

inline constexpr unsigned char kDashboardHtml[] = {
${hex}};

}  // namespace nibbler
")
file(COPY_FILE "${OUT}.tmp" "${OUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUT}.tmp")
