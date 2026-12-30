// problem.h - why a request gets no answer, and how the client is told: an HTTP status and the error body of the API it
// speaks. Also the small things every route does with a request and an answer.
#pragma once

#include <expected>
#include <string>
#include <string_view>
#include <utility>

#include "sdk/api/result.h"
#include "sdk/json/json.h"
#include "server/dialects/values.h"
#include "server/dialects/writer.h"
#include "server/http/http.h"

namespace nibbler::api {

struct Problem {
    int status = 400;
    std::string type = "invalid_request_error";
    std::string message;               // a sentence for the client
    std::string param, code;           // OpenAI's: the field it is about, and a word for programs; empty: none

    Problem() = default;
    explicit Problem(std::string sentence, std::string field = {}, std::string word = {})
        : message(std::move(sentence)), param(std::move(field)), code(std::move(word)) {}
    // The status follows from whose fault it is.
    explicit Problem(const Error& e);
    Problem(int http_status, std::string_view kind, std::string sentence, std::string field = {}, std::string word = {})
        : status(http_status), type(kind), message(std::move(sentence)), param(std::move(field)), code(std::move(word)) {}
};

template <class T>
using Checked = std::expected<T, Problem>;

std::string problem_body(const Problem&, dialects::Api api = dialects::Api::chat);

void send_json(http::Response&, int status, std::string_view body);
void send_problem(http::Response&, const Problem&, dialects::Api api = dialects::Api::chat);

// The body of a request as a JSON object; an empty body is an empty object. `doc` holds it.
Checked<json::Value> read_body(const http::Request&, json::Document& doc);

using dialects::truthy;

// A value as an error message shows it: JSON, cut to 80 characters.
std::string shown(const json::Value&);

// A name in lower case (ASCII).
std::string lower(std::string_view);

}  // namespace nibbler::api
