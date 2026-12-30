// status.cpp - the routes that tell how the server is (status.h).
#include "server/api/status.h"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <format>
#include <vector>

#include "sdk/json/builder.h"
#include "server/api/problem.h"
#include "server/base/base.h"
#include "server/version.h"
#include "server/watch/agents.h"
#include "server/watch/routes.h"

namespace nibbler::api {

namespace {

using models::ModelState;
using models::ModelStatus;
using Model = models::Table::Model;

void not_found(http::Response& out, std::string_view what) {
    send_problem(out, Problem(404, "invalid_request_error", std::format("there is no such {}", what)));
}

// The model of the route and what is known about it. Null after a 404.
Model* about(Service& s, const http::Request& in, http::Response& out, ModelStatus& status) {
    Model* m = asked_model(s, in);
    if (!m) return not_found(out, "model"), nullptr;
    status = s.models.status(*m);
    return m;
}

// The engine's own status, if the model is loaded.
std::optional<Status> engine_status(Service& s, const Model& m) {
    std::optional<Status> st;
    s.models.peek(m, [&](Engine& e, const Need&) { st = e.status(); });
    return st;
}

}  // namespace

void health(Service& s, http::Request& in, http::Response& out) {
    ModelStatus m;
    const Model* model = about(s, in, out, m);
    if (!model) return;
    const auto st = engine_status(s, *model);
    const bool failed = st && st->failed;
    std::string answer;
    json::Builder j(answer);
    j.begin_object().member("status", failed ? "error" : "ok").member("service", "nibbler").member("version", kVersion);
    j.member("model", m.id).member("max_context", m.context);
    j.member("images", m.need.abilities.pictures).member("image_fetch", s.settings.image_fetch);
    j.member("api_key", !s.settings.api_key.empty());
    j.member("loaded", m.state == ModelState::loaded).member("loading", m.state == ModelState::loading);
    if (failed) j.member("error", "the model has stopped working: unload it, and the next request loads it again");
    else if (!m.error.empty()) j.member("error", m.error);
    j.end_object();
    send_json(out, failed ? 503 : 200, answer);
}

void props(Service& s, http::Request& in, http::Response& out) {
    ModelStatus m;
    Model* model = about(s, in, out, m);
    if (!model) return;
    const auto front = s.models.front(*model);
    if (!front) return send_problem(out, Problem(front.error()));
    const Facts& f = (*front)->facts();
    const Abilities& can = m.need.abilities;
    std::string answer;
    json::Builder j(answer);
    j.begin_object().key("default_generation_settings").begin_object().member("n_ctx", m.context);
    j.key("params").begin_object().member("temperature", round_to(f.sampling.temperature, 4));
    j.member("top_p", round_to(f.sampling.top_p, 4)).member("min_p", round_to(f.sampling.min_p, 4));
    j.member("top_k", f.sampling.top_k).member("n_predict", -1).end_object().end_object();
    j.member("total_slots", m.need.slots).member("model_alias", m.id).member("model_path", m.folder);
    j.member("chat_template", std::format("built into the kernel {}", m.kernel));
    j.key("modalities").begin_object().member("vision", can.pictures).member("video", can.videos).end_object();
    j.key("chat_template_caps").begin_object().member("supports_tool_calls", can.tools);
    j.member("supports_parallel_tool_calls", can.tools).member("supports_system_role", true);
    j.member("supports_reasoning_effort", !f.efforts.empty()).member("supports_preserve_reasoning", f.think_open >= 0);
    j.end_object().member("models_autoload", s.settings.switch_on_request).member("is_sleeping", false);
    j.member("build_info", std::format("nibbler {}", kVersion));
    j.key("nibbler").begin_object().member("version", kVersion).member("kernel", m.kernel).member("kernel_version", m.kernel_version);
    j.key("capabilities").begin_array();
    if (can.logprobs) j.string("logprobs");
    if (can.pictures) j.string("vision");
    if (can.videos) j.string("video");
    j.end_array().end_object().end_object();
    send_json(out, 200, answer);
}

void slots(Service& s, http::Request& in, http::Response& out) {
    ModelStatus m;
    const Model* model = about(s, in, out, m);
    if (!model) return;
    const auto st = engine_status(s, *model);
    std::string answer;
    json::Builder j(answer);
    j.begin_array();
    const size_t n = st ? st->slots.size() : 0;   // a model that is not loaded has none
    for (size_t i = 0; i < n; ++i) {
        const Slot& slot = st->slots[i];
        const bool busy = slot.request != 0;
        const auto r = busy ? s.running(*model, slot.request) : std::nullopt;
        const auto optional = [&](std::string_view name, bool there, double v, int decimals) {
            if (there) j.member(name, round_to(v, decimals));
            else j.member(name, nullptr);
        };
        const auto count = [&](std::string_view name, bool there, int64_t v) {
            if (there) j.member(name, v);
            else j.member(name, nullptr);
        };
        constexpr std::string_view kStates[] = {"idle", "prefill", "decoding"};
        j.begin_object().member("id", static_cast<int64_t>(i)).member("n_ctx", st->context).member("is_processing", busy);
        j.member("state", kStates[static_cast<int>(slot.state)]);
        if (r) j.member("api", r->api).member("model", r->asked).member("path", r->path).member("started", round_to(r->started, 3));
        else j.member("api", nullptr).member("model", nullptr).member("path", nullptr).member("started", nullptr);
        j.member("prompt_tokens", slot.prompt_tokens).member("prefill_done", slot.read);
        count("reused", busy, slot.cached);
        optional("prompt_ms", busy && slot.prompt_ms >= 0, slot.prompt_ms, 1);
        // Moves together with prefill_done, step by step: the reading speed between two looks is the quotient of both.
        optional("read_ms", busy, slot.read_ms, 1);
        optional("ttft_s", busy && slot.first_token_s >= 0, slot.first_token_s, 3);
        j.member("generated", slot.written);
        count("max_tokens", busy, slot.max_tokens);
        j.member("tok_s", busy ? round_to(slot.tokens_per_s, 1) : 0.0).member("ctx_used", slot.context_used);
        optional("draft_len", busy && slot.tokens_per_round > 0, slot.tokens_per_round, 2);
        count("drafts_offered", busy, slot.drafted);
        count("drafts_accepted", busy, slot.drafts_kept);
        j.end_object();
    }
    j.end_array();
    send_json(out, 200, answer);
}

void status(Service& s, http::Request& in, http::Response& out) {
    // In this order a request is never missed, at worst counted twice for a moment.
    const int64_t preparing = s.counts.preparing;
    const int64_t ended = s.counts.ended;
    const int64_t taken = s.counts.taken;
    ModelStatus m;
    const Model* model = about(s, in, out, m);
    if (!model) return;
    const auto st = engine_status(s, *model);
    int64_t busy = 0;
    if (st)
        for (const Slot& slot : st->slots) busy += slot.request != 0;
    // The engine may still show a request whose answer is already out.
    const int64_t running = std::min(busy, taken - ended);
    const int64_t queued = taken - ended - running + preparing;
    std::string answer;
    json::Builder j(answer);
    const std::u8string folder = std::filesystem::path(std::u8string(m.folder.begin(), m.folder.end())).filename().u8string();
    j.begin_object().member("engine", std::format("nibbler {}", kVersion)).member("model", m.id);
    j.member("checkpoint", std::string(folder.begin(), folder.end()));   // its name only, not where it is
    j.key("concurrency").begin_object().member("running", running).member("queued", queued).member("serving", m.need.slots);
    j.end_object().key("activity").begin_object().member("requests", taken).member("in_flight", running + queued).end_object();
    j.key("context").begin_object().member("native", m.context).member("max_positions", m.context).end_object();
    j.key("dialects").begin_array().string("/v1/chat/completions").string("/v1/messages").string("/v1/responses").end_array();
    j.end_object();
    send_json(out, 200, answer);
}

void metrics(Service& s, http::Request& in, http::Response& out) {
    ModelStatus m;
    const Model* model = about(s, in, out, m);
    if (!model) return;
    std::string engine;
    s.models.peek(*model, [&](Engine& e, const Need& need) {
        const Status st = e.status();
        json::Builder j(engine);
        j.begin_object().member("model", m.id).member("kernel", m.kernel).member("slots", need.slots);
        j.member("queued", st.queued).member("rounds", st.rounds);
        j.key("cache").begin_object().member("conversations", st.conversations).member("lookups", st.lookups);
        j.member("hits", st.hits).member("tokens_reused", st.tokens_reused).member("evictions", st.evictions).end_object();
        j.key("extras").raw(e.extras()).end_object();
    });
    std::string answer = s.metrics.json(engine);
    // The parts of the server that keep things between requests.
    std::string more;
    json::Builder j(more);
    const auto g = s.grammars.stats();
    j.begin_object().key("grammars").begin_object().member("kept", static_cast<uint64_t>(g.grammars));
    j.member("bytes", static_cast<uint64_t>(g.bytes)).member("hits", g.hits).member("misses", g.misses);
    j.member("evictions", g.evictions).member("compiles", g.compiles).member("failures", g.failures).member("waits", g.waits);
    j.member("compile_ms", round_to(g.compile_ms, 1)).end_object();
    const auto p = s.media.stats();
    j.key("media").begin_object().member("requests", p.requests).member("pictures", p.pictures).member("videos", p.videos);
    j.member("known", p.known).member("tool_pictures", p.tool_pictures).member("attach_ms", round_to(p.attach_ms, 1));
    j.member("fetch", p.fetch).end_object().end_object();
    answer.pop_back();
    answer += ",\"server\":" + more + "}";
    send_json(out, 200, answer);
}

void monitor(Service& s, http::Request& in, http::Response& out) {
    const std::string_view id = in.query_value("id");
    if (!id.data()) return send_json(out, 200, s.monitor.list_json());
    std::string answer;
    if (!s.monitor.detail_json(id, answer)) return not_found(out, "request");
    send_json(out, 200, answer);
}

void clear_monitor(Service& s, http::Request&, http::Response& out) {
    std::string answer;
    json::Builder(answer).begin_object().member("remaining", static_cast<int64_t>(s.monitor.clear())).end_object();
    send_json(out, 200, answer);
}

void agents(Service& s, http::Request& in, http::Response& out) {
    double window = 3 * 3600;
    if (const std::string_view w = in.query_value("window"); w.data()) {
        const auto [end, e] = std::from_chars(w.data(), w.data() + w.size(), window);
        if (e != std::errc() || end != w.data() + w.size() || !(window >= 0 && window <= 1e9))
            return send_problem(out, Problem("window: send a number of seconds"));
    }
    send_json(out, 200, watch::agents_json(s.monitor, unix_now(), window));
}

void agent(Service& s, http::Request& in, http::Response& out) {
    std::string answer;
    if (!watch::agent_json(s.monitor, in.query_value("key"), answer)) return not_found(out, "agent");
    send_json(out, 200, answer);
}

void routes(Service& s, http::Request& in, http::Response& out) {
    uint64_t since = 0;
    if (const std::string_view v = in.query_value("since"); !v.empty()) {
        const auto [end, e] = std::from_chars(v.data(), v.data() + v.size(), since);
        if (e != std::errc() || end != v.data() + v.size())
            return send_problem(out, Problem("since: send the 'next' of the last answer"));
    }
    ModelStatus m;
    Model* model = about(s, in, out, m);
    if (!model) return;
    std::vector<Route> records;
    uint64_t next = since;
    std::shared_ptr<const Front> front;
    if (s.models.peek(*model, [&](Engine& e, const Need& need) {
            if (need.abilities.routes) next = e.routes(since, watch::kRoutesPerAnswer, records);
        }))
        if (auto f = s.models.front(*model)) front = *f;
    std::string answer;
    watch::routes_json(answer, front.get(), m.id, records, since, next);
    send_json(out, 200, answer);
}

}  // namespace nibbler::api
