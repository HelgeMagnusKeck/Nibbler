// tools.h - what a chat request says about tools: the functions it offers, whether the model may, must or must not call
// one, and how many calls the reply may have.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/result.h"
#include "sdk/json/json.h"
#include "server/dialects/translate.h"
#include "server/grammar/structured.h"

namespace nibbler::api {

// One offered function. The views and pointers lead into the request.
struct Tool {
    std::string_view name;
    json::Value function;                      // {"name", "description", "parameters", ...}
    const json::Value* parameters = nullptr;   // the JSON schema of its arguments; null: none given
    bool strict = false;                       // every call must fit the schema
    std::string field;          // where it stands in the request as the client sent it: "tools[2].function"
    std::string schema_field;   // and its schema: "tools[2].function.parameters", for Messages "tools[2].input_schema"
};

using grammar::ToolChoice;

struct ToolSet {
    std::vector<Tool> tools;                   // what the model is offered, in the request's order; none with `none`
    ToolChoice choice = ToolChoice::automatic;
    std::string forced;                        // the tool that must be called: `named`, or `required` with only one tool
    bool parallel = true;                      // false: at most one call

    bool must_call() const { return choice == ToolChoice::required || choice == ToolChoice::named; }
    // The reply ends with its first complete call.
    bool one_call() const { return choice == ToolChoice::named || !parallel; }
};

// Reads `tools`, `tool_choice` and `parallel_tool_calls` of a chat request, which for Messages and Responses is the
// translated one. `api` and `sent` (Responses) say what the client called the fields, for `field` and the errors.
// The request must have its tools in the client's order and must outlive the result.
//
// A list of tools that is malformed is not refused here: the kernel's front does that, and entries this cannot read are
// left out. The error's message begins with the field it is about and a colon, e.g. "tools[2].function.strict: ...";
// error_field() gives the field for the `param` of an error reply.
Result<ToolSet> read_tools(const json::Value& chat_request, dialects::Api api = dialects::Api::chat,
                           const dialects::ResponsesInfo& sent = {});

// The field a message of read_tools() is about; for everything inside `tool_choice` that is "tool_choice".
std::string_view error_field(std::string_view message);

}  // namespace nibbler::api
