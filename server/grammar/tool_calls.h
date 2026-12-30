// tool_calls.h - the tool calls of a reply written as GBNF rules in the model's own call format (language.h), with each
// strict tool's arguments held to its parameter schema (json_schema.h).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "sdk/api/result.h"
#include "sdk/json/json.h"
#include "server/grammar/language.h"

namespace nibbler::grammar {

// One offered tool. The views and the schema belong to the request and must live as long as the call they are given to.
struct Tool {
    std::string_view name;
    const json::Value* parameters = nullptr;   // the function's parameter schema; null: none given
    bool strict = false;                       // arguments held to `parameters`; else any arguments a reader takes
    std::string param;                         // where the schema stands in the client's request, for errors
};

// Appends rules for ONE call's body, for any of `tools`: what follows the token `open` up to and including the last
// thing of a call (the token `close`, or the text `end` when the format has no such token). The rule is `name`, helpers
// begin with `name` + "-". `calls.problem` must be empty. On an error `gbnf` is left as it was.
Result<> tool_call_rules(std::span<const Tool> tools, std::string_view name, const CallSyntax& calls, std::string& gbnf);

// Appends a whole grammar for a reply that is tool calls only: optional white space, between min_calls and max_calls
// calls (max_calls < 0: no limit) of `tools`, then the token `end`. On an error `gbnf` is left as it was.
Result<> tool_choice_gbnf(std::span<const Tool> tools, int min_calls, int max_calls, const CallSyntax& calls, int32_t end,
                          std::string& gbnf);

}  // namespace nibbler::grammar
