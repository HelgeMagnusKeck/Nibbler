// problem.cpp - errors for clients, and reading and answering in JSON (problem.h).
#include "server/api/problem.h"

#include <format>


namespace nibbler::api {

Problem::Problem(const Error& e) : message(e.message) {
    if (e.fault == Fault::request) return;
    status = e.fault == Fault::busy ? 503 : 500;
    type = "server_error";
}

std::string problem_body(const Problem& p, dialects::Api api) {
    return dialects::error_body(api, p.type, p.message, p.param, p.code);
}

void send_json(http::Response& out, int status, std::string_view body) { out.send(status, "application/json", body); }

void send_problem(http::Response& out, const Problem& p, dialects::Api api) {
    send_json(out, p.status, problem_body(p, api));
}

Checked<json::Value> read_body(const http::Request& in, json::Document& doc) {
    const std::string_view body(in.body.data(), in.body.size());
    if (body.find_first_not_of(" \t\r\n") == body.npos) return json::Value::object({});
    if (!doc.parse(body)) {
        const json::Position at = json::locate(body, doc.error().offset);
        return std::unexpected(Problem(std::format("the request is not JSON: {} (line {}, column {})",
                                                   json::message(doc.error().code), at.line, at.column)));
    }
    if (!doc.root().is_object()) return std::unexpected(Problem("send a JSON object"));
    return doc.root();
}

std::string shown(const json::Value& v) { return dialects::brief(v, 80); }

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return out;
}

}  // namespace nibbler::api
