// fields.h - the fields every generating request can have, whatever its API: length, sampling, stops, thinking budget,
// caching. What is about tools is in tools.h, about the form of the answer in server/grammar/structured.h.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/kernel.h"
#include "sdk/json/json.h"
#include "server/api/problem.h"
#include "server/dialects/translate.h"

namespace nibbler::api {

struct Fields {
    bool stream = false;
    bool include_usage = false;       // stream_options.include_usage
    bool return_progress = false;     // llama.cpp's: events while the prompt is read
    bool timings_per_token = false;   // llama.cpp's
    int64_t max_tokens = -1;          // -1: all the room the context leaves
    Sampling sampling;                // over the model's defaults
    bool seeded = false;              // sampling.seed is the client's
    bool logprobs = false;
    int32_t top_logprobs = 0;
    std::vector<std::string> stops;
    int64_t think_budget = 0;         // the client's own limit for the thinking; 0: none
    bool think_free = false;          // it asked for none, so no room is kept for the answer either
    std::string cache_salt;           // vLLM's: cached text is shared only between requests with the same one
    bool cache = true;                // llama.cpp's cache_prompt
    std::string prediction;           // OpenAI's predicted output, for the counts; empty: none
    enum class Priority : uint8_t { automatic, watched, patient } priority = Priority::automatic;   // service_tier
};

inline constexpr int32_t kMostAlternatives = 20;   // top_logprobs

// Reads the fields of a chat request (for Messages and Responses the translated one) or a text completion. `api` gives
// the names in the errors. A wrong value is refused before anything runs; unknown fields are ignored.
Checked<Fields> read_fields(const json::Value& request, dialects::Api api, const Sampling& defaults);

}  // namespace nibbler::api
