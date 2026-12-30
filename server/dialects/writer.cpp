// writer.cpp - what the answers of all APIs share: the factory, ids, usage, timings and error bodies (writer.h).
#include "server/dialects/writer.h"

#include <algorithm>

#include "sdk/json/builder.h"
#include "server/base/base.h"
#include "server/dialects/writers.h"

namespace nibbler::dialects {

std::unique_ptr<Writer> make_writer(Api api, const Form& form) {
    switch (api) {
        case Api::completions: return make_completion_writer(form);
        case Api::messages: return make_messages_writer(form);
        case Api::responses: return make_responses_writer(form);
        default: return make_chat_writer(form);
    }
}

std::string new_call_id() { return "call_" + random_hex(24); }

std::string timings_json(const Timings& t) {
    const auto per_token = [](double ms, int64_t n) { return n > 0 ? round_to(ms / static_cast<double>(n), 3) : 0.0; };
    const auto per_second = [](double ms, int64_t n) { return ms > 0 ? round_to(static_cast<double>(n) * 1000.0 / ms, 1) : 0.0; };
    std::string s;
    json::Builder j(s);
    j.begin_object().member("cache_n", t.cached).member("prompt_n", t.read).member("prompt_ms", round_to(t.read_ms, 1));
    j.member("prompt_per_token_ms", per_token(t.read_ms, t.read));
    j.member("prompt_per_second", per_second(t.read_ms, t.read));
    j.member("predicted_n", t.written).member("predicted_ms", round_to(t.write_ms, 1));
    j.member("predicted_per_token_ms", per_token(t.write_ms, t.rated));
    j.member("predicted_per_second", per_second(t.write_ms, t.rated));
    if (t.drafted >= 0) j.member("draft_n", t.drafted).member("draft_n_accepted", t.drafts_kept);
    j.end_object();
    return s;
}

std::string usage_json(const End& e) {
    std::string s;
    json::Builder j(s);
    j.begin_object().member("prompt_tokens", e.prompt_tokens).member("completion_tokens", e.completion_tokens);
    j.member("total_tokens", e.prompt_tokens + e.completion_tokens);
    j.key("prompt_tokens_details").begin_object().member("cached_tokens", e.cached_tokens).end_object();
    if (e.prediction_tokens > 0 || e.reasoning_tokens > 0) {
        const int64_t kept = std::clamp<int64_t>(e.prediction_kept, 0, e.prediction_tokens);
        j.key("completion_tokens_details").begin_object();
        if (e.reasoning_tokens > 0) j.member("reasoning_tokens", e.reasoning_tokens);
        if (e.prediction_tokens > 0)
            j.member("accepted_prediction_tokens", kept).member("rejected_prediction_tokens", e.prediction_tokens - kept);
        j.end_object();
    }
    j.end_object();
    return s;
}

std::string error_body(Api api, std::string_view type, std::string_view message, std::string_view param,
                       std::string_view code) {
    std::string s;
    json::Builder j(s);
    const auto text_or_null = [&](std::string_view name, std::string_view text) {
        if (text.empty()) j.member(name, nullptr);
        else j.member(name, text);
    };
    j.begin_object();
    if (api == Api::messages) j.member("type", "error");
    j.key("error").begin_object();
    if (api == Api::responses) {
        j.member("message", message).member("type", type);
        text_or_null("param", param);
        text_or_null("code", code);
    } else {
        j.member("type", type);
        if (!param.empty() || !code.empty()) text_or_null("param", param);
        if (!code.empty()) j.member("code", code);
        j.member("message", message);
    }
    j.end_object().end_object();
    return s;
}

std::string error_body(Api api, const Refusal& refusal) {
    return error_body(api, "invalid_request_error", refusal.message, refusal.param, refusal.code);
}

}  // namespace nibbler::dialects
