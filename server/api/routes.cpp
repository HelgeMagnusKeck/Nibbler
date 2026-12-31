// routes.cpp - the table of routes (routes.h).
#include "server/api/routes.h"

#include <format>

#include "server/api/generate.h"
#include "server/api/models.h"
#include "server/api/problem.h"
#include "server/api/status.h"
#include "server/dashboard/dashboard.h"

namespace nibbler::api {

namespace {

using dialects::Api;
using Answer = void (*)(Service&, http::Request&, http::Response&);

// What a route asks of a request beside the key.
enum class Access : uint8_t {
    open,     // no key either: it tells nothing about anybody's requests
    read,
    act,      // does something: not for foreign web pages
    clear,    // the same, but the body does not matter
    control,  // loads and unloads models: as `act`, and without a key only from this computer
};

struct Route {
    http::Method method;
    std::string_view path;
    Access access;
    Answer answer;
    Api api = Api::chat;   // whose form its errors have
};

constexpr auto kGet = http::Method::kGet, kPost = http::Method::kPost, kDelete = http::Method::kDelete;

template <Api api>
void generating(Service& s, http::Request& in, http::Response& out) {
    generate(s, in, out, api);
}
void page(Service&, http::Request&, http::Response& out) {
    out.header("Cache-Control", "no-cache");
    out.header("X-Content-Type-Options", "nosniff");
    out.header("Referrer-Policy", "no-referrer");
    out.header("Content-Security-Policy", kDashboardPolicy);
    out.send(200, "text/html; charset=utf-8", dashboard_page());
}
void list(Service& s, http::Request&, http::Response& out) { list_models(s, out); }
void describe(Service& s, http::Request&, http::Response& out) { describe_models(s, out); }
void memory(Service& s, http::Request&, http::Response& out) { describe_memory(s, out); }
void kernels(Service& s, http::Request&, http::Response& out) { describe_kernels(s, out); }
void no_downloads(Service&, http::Request&, http::Response& out) {
    send_problem(out, Problem(501, "unsupported", "this server neither downloads nor deletes models: they are listed in its settings",
                              {}, "unsupported_endpoint"));
}

constexpr Route kRoutes[] = {
    {kPost, "/v1/chat/completions", Access::act, generating<Api::chat>},
    {kPost, "/v1/completions", Access::act, generating<Api::completions>},
    {kPost, "/v1/messages", Access::act, generating<Api::messages>, Api::messages},
    {kPost, "/v1/messages/count_tokens", Access::act, count_tokens, Api::messages},
    {kPost, "/v1/responses", Access::act, generating<Api::responses>, Api::responses},
    {kPost, "/apply-template", Access::act, apply_template},
    {kPost, "/tokenize", Access::act, tokenize},
    {kPost, "/detokenize", Access::act, detokenize},
    {kGet, "/v1/models", Access::read, list},
    {kGet, "/models", Access::read, list},
    {kPost, "/models/load", Access::control, load_model},
    {kPost, "/models/unload", Access::control, unload_model},
    {kPost, "/models", Access::control, no_downloads},
    {kDelete, "/models", Access::control, no_downloads},
    {kGet, "/health", Access::open, health},
    {kGet, "/api/health", Access::open, health},
    {kGet, "/", Access::open, page},   // it holds no data and asks for the key itself
    {kGet, "/dashboard", Access::open, page},
    {kGet, "/props", Access::read, props},
    {kGet, "/slots", Access::read, slots},
    {kGet, "/metrics", Access::read, metrics},
    {kGet, "/v1/status", Access::read, status},
    {kGet, "/api/models", Access::read, describe},
    {kGet, "/api/memory", Access::read, memory},
    {kGet, "/api/kernels", Access::read, kernels},
    {kGet, "/api/monitor", Access::read, monitor},
    {kPost, "/api/monitor/clear", Access::clear, clear_monitor},
    {kGet, "/api/agents", Access::read, agents},
    {kGet, "/api/agents/detail", Access::read, agent},
    {kGet, "/api/routes", Access::read, routes},
};

// Families of OpenAI's API this server does not have.
constexpr std::string_view kMissing[] = {"/v1/embeddings", "/v1/audio",      "/v1/images",     "/v1/moderations", "/v1/files",
                                         "/v1/batches",    "/v1/fine_tuning", "/v1/assistants", "/v1/threads",     "/v1/realtime"};

Problem unknown_path(std::string_view method, std::string_view path) {
    for (const std::string_view f : kMissing)
        if (path == f || (path.starts_with(f) && path[f.size()] == '/'))
            return Problem(501, "unsupported",
                           std::format("this server has no {}: it serves /v1/chat/completions, /v1/completions, /v1/messages and "
                                       "/v1/responses", f), {}, "unsupported_endpoint");
    return Problem(404, "invalid_request_error", std::format("there is nothing at {} {}", method, path), {}, "unknown_url");
}

// A browser gives a page the answer only if the answer names the page, and asks first whether it may send JSON at all.
void tell_browser(const Guard& guard, const http::Request& in, http::Response& out) {
    out.header("Vary", "Origin");
    if (!guard.page_allowed(in)) return;
    out.header("Access-Control-Allow-Origin", in.header("origin"));
    if (in.method != http::Method::kOptions) {
        out.header("Access-Control-Expose-Headers", "X-Request-Id");
        return;
    }
    out.header("Access-Control-Allow-Methods", "GET, POST, DELETE");
    const std::string_view asked = in.header("access-control-request-headers");
    if (!asked.empty()) out.header("Access-Control-Allow-Headers", asked);
    if (in.header("access-control-request-private-network") == "true") out.header("Access-Control-Allow-Private-Network", "true");
    out.header("Access-Control-Max-Age", "600");
}

}  // namespace

void answer_request(Service& s, const Guard& guard, http::Request& in, http::Response& out) {
    std::string_view path = in.path;
    while (path.size() > 1 && path.ends_with('/')) path.remove_suffix(1);
    if (path.starts_with("/v1/v1/")) path.remove_prefix(3);   // a client that adds /v1 to an address that has it
    const http::Method method = in.method == http::Method::kHead ? kGet : in.method;
    if (in.header("origin").data()) tell_browser(guard, in, out);
    if (method == http::Method::kOptions) {
        out.send(204, {}, {});
        return;
    }

    const Route* route = nullptr;
    bool other_method = false;
    for (const Route& r : kRoutes) {
        if (r.path != path) continue;
        if (r.method == method) route = &r;
        else other_method = true;
    }
    const Access access = route ? route->access : Access::read;
    auto no = guard.check_host(in);
    if (!no && access != Access::open) no = guard.check_key(in);
    if (!no && (access == Access::act || access == Access::control || access == Access::clear)) {
        no = guard.check_page(in);
        if (no && no->status == 415 && access == Access::clear) no.reset();
    }
    if (!no && access == Access::control) no = guard.check_near(in);
    if (no) return send_problem(out, *no, route ? route->api : Api::chat);

    if (route) return route->answer(s, in, out);
    if (method == kGet && path.starts_with("/v1/models/")) {
        std::string id(path.substr(11));
        id.resize(http::percent_decode(id.data(), id.size()));
        return list_models(s, out, id);
    }
    if (path.starts_with("/v1/responses/"))
        return send_problem(out, Problem(404, "invalid_request_error",
                                         "this server keeps no responses: send the whole conversation to POST /v1/responses", {},
                                         "not_found"), Api::responses);
    if (other_method) {
        const std::string_view right = method == kGet ? "POST" : "GET";
        out.header("Allow", right);
        return send_problem(out, Problem(405, "invalid_request_error", std::format("{} answers a {}", path, right)));
    }
    send_problem(out, unknown_path(method == kGet ? "GET" : method == kPost ? "POST" : "DELETE", path));
}

}  // namespace nibbler::api
