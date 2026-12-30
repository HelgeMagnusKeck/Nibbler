// routes.cpp - the answer of GET /api/routes (routes.h).
#include "server/watch/routes.h"

#include "sdk/json/builder.h"
#include "sdk/text/utf8.h"

namespace nibbler::watch {

void routes_json(std::string& out, const Front* front, std::string_view model, std::span<const Route> records,
                 uint64_t since, uint64_t next) {
    const Facts none;
    const Facts& facts = front ? front->facts() : none;
    if (!front) records = {};
    // `since` ahead of the engine's count: it is a number of an engine that is gone.
    const bool dropped = since > 0 && (next < since || (!records.empty() && records.front().seq > since + 1));
    json::Builder j(out);
    j.begin_object().key("model");
    if (front) j.string(model);
    else j.null();
    j.member("layers", facts.route_layers).member("experts", facts.route_experts).member("top_k", facts.route_top_k);
    j.member("next", next).member("dropped", dropped).key("tokens").begin_array();
    std::string text;
    for (const Route& r : records) {
        text.clear();
        text::utf8_sanitize(front->token_bytes(r.token), text);   // a token may end inside a character
        j.begin_object().member("seq", r.seq).member("request", r.request).member("slot", r.slot);
        j.member("id", r.token).member("text", text).key("experts").begin_array();
        for (const uint16_t e : r.experts) j.integer(e);
        j.end_array().end_object();
    }
    j.end_array().end_object();
}

}  // namespace nibbler::watch
