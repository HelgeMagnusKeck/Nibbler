// values.h - reading JSON the way clients expect it: which values count as "set", and a value as a short text for an
// error message.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include "sdk/json/json.h"

namespace nibbler::dialects {

// False for null, false, 0, and an empty string, list or object: how the public APIs treat a field that is there but
// says nothing.
bool truthy(const json::Value& value) noexcept;

// At most `max_bytes` of a text, cut between characters.
std::string_view head(std::string_view text, size_t max_bytes) noexcept;

// A value as JSON for a sentence, cut to about `max_bytes` with "..." at the end.
std::string brief(const json::Value& value, size_t max_bytes);

}  // namespace nibbler::dialects
