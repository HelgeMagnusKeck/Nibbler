// client.h - one question to an HTTP server on this computer or its network, for a program that has to know what a
// running server knows.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace nibbler::http {

// GET `path`: the body of a 200, or nothing if there was no such answer within the time. `address` and `port` are
// those of the server's Config; where that means several, it is asked through 127.0.0.1. Any thread.
std::optional<std::string> get(std::string_view address, uint16_t port, std::string_view path, std::string_view api_key,
                               uint32_t timeout_ms);

}  // namespace nibbler::http
