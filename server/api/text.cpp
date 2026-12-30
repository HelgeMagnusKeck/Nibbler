// text.cpp - the routes about prompts and tokens that need no loaded model (generate.h).
#include <vector>

#include "sdk/json/builder.h"
#include "sdk/text/utf8.h"
#include "server/api/generate.h"
#include "server/api/render.h"

namespace nibbler::api {

namespace {

// What these routes begin with: the body, the model it names and that model's front.
struct Asked {
    json::Document doc;
    json::Value body;
    models::Table::Model* model = nullptr;
    std::shared_ptr<const Front> front;
};
bool begin(Service& s, const http::Request& in, http::Response& out, Asked& a, dialects::Api api = dialects::Api::chat) {
    auto body = read_body(in, a.doc);
    if (!body) return send_problem(out, body.error(), api), false;
    a.body = *body;
    a.model = choose_model(s, a.body["model"].as_string());
    if (!a.model) {
        send_problem(out, Problem(404, "invalid_request_error", "there is no model " + shown(a.body["model"]), "model", "model_not_found"), api);
        return false;
    }
    auto front = s.models.front(*a.model);
    if (!front) return send_problem(out, Problem(front.error()), api), false;
    a.front = std::move(*front);
    return true;
}

}  // namespace

void count_tokens(Service& s, http::Request& in, http::Response& out) {
    Asked a;
    if (!begin(s, in, out, a, dialects::Api::messages)) return;
    const auto text = dialects::messages_to_chat(a.body);
    if (!text) return send_problem(out, Problem(text.error().message), dialects::Api::messages);
    json::Document doc;
    json::ParseOptions room;
    room.max_nodes = dialects::kTranslatedNodes;
    if (!doc.parse(*text, room))
        return send_problem(out, Problem(500, "server_error", "the request could not be translated"), dialects::Api::messages);
    const auto r = render(s, *a.front, s.models.status(*a.model).need, doc.root(), *text, {});
    if (!r) return send_problem(out, r.error(), dialects::Api::messages);
    std::string answer;
    json::Builder(answer).begin_object().member("input_tokens", static_cast<int64_t>(r->prompt->ids.size())).end_object();
    send_json(out, 200, answer);
}

void apply_template(Service& s, http::Request& in, http::Response& out) {
    Asked a;
    if (!begin(s, in, out, a)) return;
    std::string text;
    json::dump(a.body, text, {.ensure_ascii = false});
    const json::Value& open = a.body["add_generation_prompt"];
    const auto r = render(s, *a.front, s.models.status(*a.model).need, a.body, text,
                          {.open_reply = open.is_null() || truthy(open), .want_text = true});
    if (!r) return send_problem(out, r.error());
    std::string prompt, answer;
    text::utf8_sanitize(r->prompt->text, prompt);
    json::Builder(answer).begin_object().member("prompt", prompt)
        .member("token_count", static_cast<int64_t>(r->prompt->ids.size())).end_object();
    send_json(out, 200, answer);
}

void tokenize(Service& s, http::Request& in, http::Response& out) {
    Asked a;
    if (!begin(s, in, out, a)) return;
    // vLLM calls the text "prompt".
    const json::Value& content = a.body["content"].is_null() ? a.body["prompt"] : a.body["content"];
    if (!content.is_string()) return send_problem(out, Problem("content: send a text", "content"));
    const json::Value& special = a.body["parse_special"];
    std::vector<int32_t> ids;
    a.front->encode(content.as_string(), special.is_null() || special.as_bool(), ids);
    std::string answer;
    json::Builder j(answer);
    j.begin_object().key("tokens").begin_array();
    for (const int32_t id : ids) j.integer(id);
    j.end_array().end_object();
    send_json(out, 200, answer);
}

void detokenize(Service& s, http::Request& in, http::Response& out) {
    Asked a;
    if (!begin(s, in, out, a)) return;
    std::string bytes, text, answer;
    if (!a.body["tokens"].is_array()) return send_problem(out, Problem("tokens: send a list of token ids", "tokens"));
    for (const json::Value& v : a.body["tokens"].items()) {
        if (!v.is_int64() || v.as_int64() < 0 || v.as_int64() >= a.front->facts().vocab)
            return send_problem(out, Problem("tokens: send a list of token ids", "tokens"));
        bytes += a.front->token_bytes(static_cast<int32_t>(v.as_int64()));
    }
    text::utf8_sanitize(bytes, text);
    json::Builder(answer).begin_object().member("content", text).end_object();
    send_json(out, 200, answer);
}

}  // namespace nibbler::api
