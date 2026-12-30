// models.cpp - the list of models, and loading and unloading them (models.h).
#include "server/api/models.h"

#include <algorithm>
#include <format>

#include "sdk/json/builder.h"
#include "server/api/problem.h"
#include "server/base/base.h"
#include "server/http/client.h"

namespace nibbler::api {

namespace {

using models::ModelState;
using models::ModelStatus;

std::string_view state_name(ModelState s) {
    constexpr std::string_view kNames[] = {"unloaded", "loading", "loaded"};
    return kNames[static_cast<int>(s)];
}

void entry(json::Builder& j, const Service& s, const ModelStatus& m) {
    j.begin_object().member("id", m.id).member("object", "model").member("created", static_cast<int64_t>(s.since));
    j.member("owned_by", "nibbler").member("path", m.folder);
    if (m.context > 0) j.member("context_length", m.context);
    j.key("status").begin_object().member("value", state_name(m.state));
    if (!m.error.empty()) j.member("failed", true);
    j.end_object().member("asleep", false);
    j.key("meta").begin_object();
    if (m.context > 0) j.member("n_ctx", m.context);
    j.end_object().key("architecture").begin_object().key("input_modalities").begin_array().string("text");
    if (m.need.abilities.pictures) j.string("image");
    if (m.need.abilities.videos) j.string("video");
    j.end_array().key("output_modalities").begin_array().string("text").end_array().end_object().end_object();
}

Problem unknown(std::string_view id) {
    return Problem(404, "invalid_request_error", std::format("there is no model '{}': GET /v1/models lists them", id), "model",
                   "model_not_found");
}

// The model a load or an unload is about; an unknown name is never taken for the default here.
models::Table::Model* named(Service& s, http::Request& in, http::Response& out) {
    json::Document doc;
    const auto body = read_body(in, doc);
    if (!body) return send_problem(out, body.error()), nullptr;
    const json::Value& name = (*body)["model"];
    if (!name.is_string()) return send_problem(out, Problem("model: send the name of a model", "model")), nullptr;
    auto* m = s.models.find(name.as_string());
    if (!m) send_problem(out, unknown(name.as_string()));
    return m;
}

bool waits(const http::Request& in) {
    const std::string_view v = in.query_value("wait");
    return v.data() && v != "0" && v != "false";
}

}  // namespace

void list_models(Service& s, http::Response& out, std::string_view id) {
    std::string answer;
    json::Builder j(answer);
    if (!id.empty()) {
        const auto* m = s.models.find(id);
        if (!m) return send_problem(out, unknown(id));
        entry(j, s, s.models.status(*m));
        return send_json(out, 200, answer);
    }
    std::string entries;
    json::Builder e(entries);
    e.begin_array();
    for (const ModelStatus& m : s.models.list()) entry(e, s, m);
    e.end_array();
    // Ollama's name for the list beside OpenAI's: some tools look for that one.
    j.begin_object().member("object", "list").key("data").raw(entries).key("models").raw(entries).end_object();
    send_json(out, 200, answer);
}

void describe_models(Service& s, http::Response& out) {
    std::string answer;
    json::Builder j(answer);
    j.begin_object().key("models").begin_array();
    const double now = unix_now();
    std::string first;
    for (const ModelStatus& m : s.models.list()) {
        if (m.is_default) first = m.id;
        const Abilities& can = m.need.abilities;
        const Facts* facts = nullptr;
        std::shared_ptr<const Front> front;
        if (!m.kernel.empty())
            if (auto f = s.models.front(*s.models.find(m.id))) front = *f, facts = &front->facts();
        j.begin_object().member("id", m.id).member("path", m.folder);
        j.key("kernel").begin_object().member("name", m.kernel).member("version", m.kernel_version).member("commit", m.kernel_commit);
        j.end_object().member("state", state_name(m.state)).member("failed", !m.error.empty());
        if (m.error.empty()) j.member("error", nullptr);
        else j.member("error", m.error);
        j.member("context", m.context).member("slots", m.need.slots);
        j.key("options").begin_object();
        for (const auto& [name, value] : m.options) j.member(name, value);
        j.end_object();
        j.key("abilities").begin_array();
        for (const auto& [has, name] : {std::pair{facts && facts->think_open >= 0, "thinking"},
                                        {can.tools, "tools"}, {can.grammar, "structured output"},
                                        {can.logprobs, "logprobs"}, {can.pictures, "pictures"}, {can.videos, "videos"},
                                        {can.routes, "routes"}})
            if (has) j.string(name);
        j.end_array();
        j.key("efforts").begin_array();
        if (facts)
            for (const std::string_view e : facts->efforts) j.string(e);
        j.end_array();
        j.member("running", m.running).member("waiting", m.waiting);
        j.member("idle", m.state == ModelState::loaded && m.running == 0);
        if (m.state == ModelState::loaded) j.member("loaded_at", round_to(m.state_since, 3));
        else j.member("loaded_at", nullptr);
        if (m.state == ModelState::loading) j.member("loading_seconds", round_to(now - m.state_since, 1));
        else j.member("loading_seconds", nullptr);
        // What the last load took is the best estimate there is.
        j.member("load_estimate_seconds", round_to(m.load_seconds > 0 ? m.load_seconds : m.need.load_seconds, 1));
        j.key("memory").begin_object().member("fixed", m.need.device_fixed).member("conversations", m.need.pool_want);
        j.member("pinned", m.need.pinned).end_object().end_object();
    }
    j.end_array().member("default", first).end_object();
    send_json(out, 200, answer);
}

void describe_memory(Service& s, http::Response& out) {
    const models::Holding h = s.models.held();
    std::string answer;
    json::Builder j(answer);
    j.begin_object().key("gpus").begin_object();
    for (const auto& [maker, m] : h.gpus) j.key(maker).begin_object().member("gpu", m.gpu).member("mapped", m.mapped).end_object();
    j.end_object().member("ram", h.ram).end_object();
    send_json(out, 200, answer);
}

models::Holding held_by_running_server(const Settings& settings) {
    models::Holding h;
    if (settings.port == 0) return h;
    auto answer = http::get(settings.host, static_cast<uint16_t>(settings.port), "/api/memory", settings.api_key, 1000);
    json::Document doc;
    if (!answer || !doc.parse(*answer) || !doc.root().is_object()) return h;
    const auto bytes = [](const json::Value& v) { return static_cast<uint64_t>(std::max<int64_t>(0, v.as_int64())); };
    h.ram = bytes(doc.root()["ram"]);
    for (const auto& [maker, m] : doc.root()["gpus"].members())
        h.gpus[std::string(maker)] = {.gpu = bytes(m["gpu"]), .mapped = bytes(m["mapped"])};
    return h;
}

std::string kernels_json(std::span<const std::shared_ptr<const models::KernelFile>> kernels) {
    constexpr std::string_view kKinds[] = {"flag", "integer", "real", "text", "path", "choice"};
    std::string answer;
    json::Builder j(answer);
    j.begin_object().key("kernels").begin_array();
    for (const auto& k : kernels) {
        j.begin_object().member("name", k->name()).member("version", k->version()).member("commit", k->commit());
        if (k->gpu().empty()) j.member("gpu", nullptr);
        else j.member("gpu", k->gpu());
        j.key("options").begin_array();
        for (const Option& o : k->options()) {
            j.begin_object().member("name", o.name).member("key", o.key).member("title", o.title).member("help", o.help);
            j.member("kind", kKinds[static_cast<int>(o.kind)]).member("default", o.def).key("choices").begin_array();
            for (std::string_view left = o.choices; !left.empty();) {
                const size_t bar = left.find('|');
                j.string(left.substr(0, bar));
                left = bar == left.npos ? std::string_view() : left.substr(bar + 1);
            }
            j.end_array().member("changes_output", o.changes_output).member("section", o.section).end_object();
        }
        j.end_array().end_object();
    }
    j.end_array().end_object();
    return answer;
}

void describe_kernels(Service& s, http::Response& out) { send_json(out, 200, kernels_json(s.models.kernels())); }

void load_model(Service& s, http::Request& in, http::Response& out) {
    auto* m = named(s, in, out);
    if (!m) return;
    if (const auto r = s.models.load(*m, waits(in)); !r) return send_problem(out, Problem(r.error()));
    send_json(out, 200, R"({"success":true})");
}

void unload_model(Service& s, http::Request& in, http::Response& out) {
    auto* m = named(s, in, out);
    if (!m) return;
    if (const auto r = s.models.unload(*m, waits(in)); !r)
        return send_problem(out, Problem(409, "invalid_request_error", r.error().message, "model", "model_busy"));
    send_json(out, 200, R"({"success":true})");
}

}  // namespace nibbler::api
