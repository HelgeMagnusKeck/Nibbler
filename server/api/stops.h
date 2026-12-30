// stops.h - the client's stop strings: read from the request, and found in the answer while it grows.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/result.h"
#include "sdk/json/json.h"

namespace nibbler::api {

// The stop strings of a chat request: `stop`, a string or a list of at most 4, or without it `stop_sequences`
// (Anthropic's name), a list of any length. Empty strings are left out. An error is about the field `stop`.
Result<std::vector<std::string>> read_stops(const json::Value& chat_request);

// Finds the first stop string in a text that comes in pieces. The text goes out up to there and not a character
// further; what could still become a stop string is held back until the next pieces decide. How the text is cut into
// pieces makes no difference to what goes out in total, nor to which string is found: the one that is complete first,
// of two that end together the longer one. Pieces of whole characters give pieces of whole characters.
class StopMatcher {
public:
    StopMatcher() = default;
    // Empty strings count for nothing.
    explicit StopMatcher(std::vector<std::string> stops);

    // Whether there is anything to look for. Without it every text passes at once.
    bool active() const { return !stops_.empty(); }

    // The next piece: appends to `out` what may go out now. After a hit nothing goes out any more.
    void push(std::string_view text, std::string& out);
    // The text is over, or something that is not text follows, which no stop string spans: appends what was held back.
    void flush(std::string& out);

    bool hit() const { return hit_ != kNone; }
    // The string that was found; empty without a hit. Valid as long as this object.
    std::string_view which() const { return hit() ? std::string_view(stops_[hit_]) : std::string_view(); }
    // What is held back at the moment. Valid until the next push() or flush().
    std::string_view held() const { return held_; }

private:
    static constexpr size_t kNone = static_cast<size_t>(-1);
    std::vector<std::string> stops_;
    std::string held_;      // a proper beginning of a stop string
    size_t hit_ = kNone;    // index into stops_
};

}  // namespace nibbler::api
