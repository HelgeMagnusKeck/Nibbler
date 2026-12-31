// fields.cpp - reading and checking the fields of a generating request (fields.h).
#include "server/api/fields.h"

#include <charconv>
#include <cmath>
#include <format>

#include "server/api/stops.h"

namespace nibbler::api {

namespace {

using dialects::Api;
using json::Value;

std::unexpected<Problem> wrong(std::string_view field, std::string_view expected, const Value& got) {
    return std::unexpected(Problem(std::format("{}: expected {}, not {}", field, expected, shown(got)), std::string(field)));
}

// The field, or null when it is missing or null: both mean the default.
const Value* given(const Value& r, std::string_view name) {
    const Value* v = r.find(name);
    return v && !v->is_null() ? v : nullptr;
}

Checked<bool> flag(const Value& r, std::string_view name, bool otherwise) {
    const Value* v = given(r, name);
    if (!v) return otherwise;
    if (!v->is_bool()) return wrong(name, "true or false", *v);
    return v->as_bool();
}

struct Range {
    std::string_view field, expected;
    float Sampling::*to;
    double low, high;
    bool low_too;             // `low` itself is allowed
};
constexpr double kAny = HUGE_VAL;
constexpr Range kRanges[] = {
    {"temperature", "a number >= 0 (0: always the most likely token)", &Sampling::temperature, 0, kAny, true},
    {"top_p", "0 < top_p <= 1", &Sampling::top_p, 0, 1, false},
    {"min_p", "0 <= min_p <= 1", &Sampling::min_p, 0, 1, true},
    {"presence_penalty", "a number", &Sampling::presence, -kAny, kAny, true},
    {"frequency_penalty", "a number", &Sampling::frequency, -kAny, kAny, true},
    {"repetition_penalty", "a number > 0 (1: off)", &Sampling::repetition, 0, kAny, false},
    {"repeat_penalty", "a number > 0 (1: off)", &Sampling::repetition, 0, kAny, false},   // llama.cpp's name for it
};

// OpenAI's predicted output: {"type": "content", "content": "..." or [{"type": "text", "text": "..."}, ...]}. It is
// only a hint that can make the reply faster, so a form this does not know is ignored.
std::string read_prediction(const Value& r) {
    const Value& p = r["prediction"];
    if (const Value* t = given(p, "type"); t && t->as_string() != "content") return {};
    const Value& c = p["content"];
    if (c.is_string()) return std::string(c.as_string());
    std::string s;
    for (const Value& part : c.items())
        if (const Value* t = given(part, "type"); !t || t->as_string() == "text") s += part["text"].as_string();
    return s;
}

Checked<uint64_t> read_seed(const Value& v) {
    if (v.is_int64()) return static_cast<uint64_t>(v.as_int64());
    if (v.is_integer()) {
        const std::string_view digits = v.integer_text();
        uint64_t n = 0;
        const auto [end, e] = std::from_chars(digits.data(), digits.data() + digits.size(), n);
        if (e == std::errc() && end == digits.data() + digits.size()) return n;
    }
    return wrong("seed", "a whole number", v);
}

}  // namespace

Checked<Fields> read_fields(const Value& r, Api api, const Sampling& defaults) {
    Fields f;
    f.sampling = defaults;
    if (const Value* n = given(r, "n"); n && !(n->is_int64() && n->as_int64() == 1))
        return std::unexpected(Problem(std::format("n: only one answer per request, not {}", shown(*n)), "n"));
    if (api == Api::completions) {
        for (const std::string_view name : {"echo", "suffix"})
            if (truthy(r[name])) return std::unexpected(Problem(std::format("{}: this server does not have it", name), std::string(name)));
        if (const Value* n = given(r, "best_of"); n && !(n->is_int64() && n->as_int64() <= 1))
            return std::unexpected(Problem(std::format("best_of: only one answer per request, not {}", shown(*n)), "best_of"));
    }
    f.stream = truthy(r["stream"]);
    f.timings_per_token = truthy(r["timings_per_token"]);
    if (const Value* o = given(r, "stream_options")) {
        if (!o->is_object()) return wrong("stream_options", "an object", *o);
        const Value& u = (*o)["include_usage"];
        if (!u.is_null() && !u.is_bool()) return wrong("stream_options.include_usage", "true or false", u);
        f.include_usage = u.as_bool();
    }
    // Text completions say with one number that they want probabilities and how many alternatives.
    const Value* number = api == Api::completions ? given(r, "logprobs") : nullptr;
    if (number && !number->is_number()) number = nullptr;
    for (const auto& [name, to] : {std::pair{"return_progress", &Fields::return_progress},
                                   std::pair{"logprobs", &Fields::logprobs}, std::pair{"cache_prompt", &Fields::cache}}) {
        if (number && to == &Fields::logprobs) continue;
        const auto v = flag(r, name, f.*to);
        if (!v) return std::unexpected(v.error());
        f.*to = *v;
    }

    // The newer name wins; 0 is taken as "not said".
    for (const std::string_view name : {"max_completion_tokens", "max_tokens"}) {
        const Value* v = given(r, name);
        if (!v) continue;
        const std::string_view sent = api == Api::responses ? "max_output_tokens" : name;
        if (!v->is_integer() || (v->is_int64() ? v->as_int64() < -1 : v->integer_text().starts_with('-')))
            return wrong(sent, "a whole number >= -1 (-1: as many as fit)", *v);
        f.max_tokens = v->is_int64() ? v->as_int64() : INT64_MAX;
        if (f.max_tokens != 0) break;
        f.max_tokens = -1;
    }

    for (const Range& range : kRanges) {
        const Value* v = given(r, range.field);
        if (!v) continue;
        const auto x = static_cast<float>(v->as_double());   // the engine's precision decides what is 0
        if (!v->is_number() || !std::isfinite(x) || x < range.low || x > range.high || (x == range.low && !range.low_too))
            return wrong(range.field, range.expected, *v);
        f.sampling.*range.to = x;
    }
    if (const Value* v = given(r, "top_k")) {
        if (!v->is_int64() || v->as_int64() < -1 || v->as_int64() > INT32_MAX)
            return wrong("top_k", "a whole number >= -1 (0 or -1: every token)", *v);
        f.sampling.top_k = static_cast<int32_t>(std::max<int64_t>(0, v->as_int64()));
    }
    if (const Value* v = given(r, "repeat_last_n")) {
        if (!v->is_int64() || v->as_int64() < 0 || v->as_int64() > INT32_MAX) return wrong("repeat_last_n", "a whole number >= 0", *v);
        f.sampling.last_n = static_cast<int32_t>(v->as_int64());
    }
    if (const Value* v = given(r, "seed")) {
        const auto seed = read_seed(*v);
        if (!seed) return std::unexpected(seed.error());
        f.sampling.seed = *seed;
        f.seeded = true;
    }
    if (number) f.logprobs = true;
    if (const Value* v = number ? number : given(r, "top_logprobs")) {
        if (!v->is_int64() || v->as_int64() < 0 || v->as_int64() > kMostAlternatives)
            return wrong(number ? "logprobs" : "top_logprobs", std::format("a whole number from 0 to {}", kMostAlternatives), *v);
        f.top_logprobs = static_cast<int32_t>(v->as_int64());
    }
    if (truthy(r["logit_bias"])) return std::unexpected(Problem("logit_bias: this server does not have it", "logit_bias"));

    auto stops = read_stops(r);
    if (!stops) return std::unexpected(Problem(stops.error().message, "stop"));
    f.stops = std::move(*stops);

    const Value* budget = nullptr;
    for (const std::string_view name : {"reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget"})
        if (!budget) budget = given(r, name);
    if (!budget) budget = given(r["thinking"], "budget_tokens");
    if (budget) {
        const double x = budget->as_double();
        if (!budget->is_number() || x != std::floor(x) || std::abs(x) > 1e15)
            return wrong("reasoning_budget_tokens", "a whole number (0: no limit)", *budget);
        f.think_budget = x > 0 ? static_cast<int64_t>(x) : 0;
        f.think_free = x <= 0;
    }
    if (const Value* v = given(r, "cache_salt")) {
        if (!v->is_string()) return wrong("cache_salt", "a text", *v);
        f.cache_salt = v->as_string();
    }
    if (api == Api::chat || api == Api::completions) f.prediction = read_prediction(r);
    // Only a hint for the order of the work, so an unknown value is no error.
    const std::string_view tier = r["service_tier"].as_string();
    if (tier == "priority") f.priority = Fields::Priority::watched;
    if (tier == "flex") f.priority = Fields::Priority::patient;
    return f;
}

}  // namespace nibbler::api
