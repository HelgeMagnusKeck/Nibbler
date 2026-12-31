// stops.cpp - reading and finding stop strings (stops.h).
#include "server/api/stops.h"

#include <algorithm>

namespace nibbler::api {

namespace {
constexpr size_t kMaxStops = 4;   // OpenAI's limit for `stop`
}

Result<std::vector<std::string>> read_stops(const json::Value& chat_request) {
    std::vector<std::string> stops;
    const auto add = [&](const json::Value& s) {
        if (!s.as_string().empty()) stops.emplace_back(s.as_string());
    };
    const json::Value& stop = chat_request["stop"];
    if (stop.is_string()) {
        add(stop);
    } else if (stop.is_array()) {
        if (stop.size() > kMaxStops) return fail("stop takes at most {} strings", kMaxStops);
        for (const json::Value& s : stop.items()) {
            if (!s.is_string()) return fail("stop must be a string or a list of strings");
            add(s);
        }
    } else if (!stop.is_null()) {
        return fail("stop must be a string or a list of strings");
    } else {
        for (const json::Value& s : chat_request["stop_sequences"].items()) add(s);
    }
    return stops;
}

StopMatcher::StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {
    std::erase_if(stops_, [](const std::string& s) { return s.empty(); });
}

void StopMatcher::push(std::string_view text, std::string& out) {
    if (hit()) return;
    if (stops_.empty()) {
        out += text;
        return;
    }
    held_ += text;
    // The first occurrence of each string is the one that is complete first.
    size_t begin = held_.npos, end = held_.npos;
    for (size_t i = 0; i < stops_.size(); ++i) {
        const size_t at = held_.find(stops_[i]);
        if (at == held_.npos) continue;
        const size_t over = at + stops_[i].size();
        if (over < end || (over == end && at < begin)) begin = at, end = over, hit_ = i;
    }
    if (hit()) {
        out.append(held_, 0, begin);
        held_.clear();
        return;
    }
    // The longest end of the text that a stop string begins with stays here.
    size_t keep = 0;
    for (const std::string& s : stops_)
        for (size_t n = std::min(s.size() - 1, held_.size()); n > keep; --n)
            if (held_.compare(held_.size() - n, n, s, 0, n) == 0) {
                keep = n;
                break;
            }
    out.append(held_, 0, held_.size() - keep);
    held_.erase(0, held_.size() - keep);
}

void StopMatcher::flush(std::string& out) {
    out += held_;
    held_.clear();
}

}  // namespace nibbler::api
