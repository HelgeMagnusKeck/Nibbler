// tools.cpp - the reading of tools, tool_choice and parallel_tool_calls (tools.h).
#include "server/api/tools.h"

#include <algorithm>

#include "server/dialects/values.h"

namespace nibbler::api {

namespace {

using dialects::Api;
using dialects::brief;
using json::Value;

constexpr size_t kShown = 80;   // bytes of a wrong value that an error quotes

// A chat request has the function in a box, {"type": "function", "function": {...}}, or bare.
const Value* boxed(const Value& tool) {
    const Value& type = tool["type"];
    return type.is_null() || type.as_string() == "function" ? tool.find("function") : nullptr;
}

// False: there is something in it that is no tool, and the kernel's front will say so.
bool read_list(const Value& tools, Api api, const dialects::ResponsesInfo& sent, std::vector<Tool>& out) {
    bool clean = tools.is_array() || !dialects::truthy(tools);
    for (size_t i = 0; i < tools.size(); ++i) {
        const Value* box = boxed(tools[i]);
        Tool tool;
        tool.function = box ? *box : tools[i];
        tool.name = tool.function["name"].as_string();
        if (tool.name.empty()) {
            clean = false;
            continue;
        }
        if (const Value* schema = tool.function.find("parameters"); schema && schema->is_object()) tool.parameters = schema;
        if (api == Api::responses) {
            // By name: namespaces make one entry of the request several tools.
            const auto it = std::find_if(sent.tools.begin(), sent.tools.end(),
                                         [&](const dialects::ResponsesTool& t) { return t.flat == tool.name; });
            tool.field = it != sent.tools.end() ? it->field : "tools";
        } else {
            tool.field = "tools[" + std::to_string(i) + "]";
            if (box && api == Api::chat) tool.field += ".function";
        }
        tool.schema_field = tool.field + (api == Api::messages ? ".input_schema" : ".parameters");
        out.push_back(std::move(tool));
    }
    return clean;
}

// Who must be called, or that nobody may.
Result<> read_choice(const Value& choice, ToolSet& set) {
    const std::string_view kind = choice.is_object() ? choice["type"].as_string() : choice.as_string();
    if (choice.is_null() || kind == "auto") {
        set.choice = ToolChoice::automatic;
    } else if (kind == "none") {
        set.choice = ToolChoice::none;
    } else if (kind == "required" || kind == "any") {
        set.choice = ToolChoice::required;
    } else if (choice.is_object() && (kind == "function" || kind == "tool" || kind == "custom")) {
        std::string_view name = choice["function"]["name"].as_string();
        if (name.empty()) name = choice["name"].as_string();
        if (name.empty()) return fail("tool_choice: a named choice needs the tool's name");
        set.choice = ToolChoice::named;
        set.forced = choice["namespace"].as_string();
        if (!set.forced.empty()) set.forced += '.';
        set.forced += name;
    } else {
        return fail("tool_choice: unsupported value {}; use auto, none, required (Anthropic: any) or a named tool",
                    brief(choice, kShown));
    }
    return {};
}

// The choice against what is offered. `clean`: from read_list.
Result<> check_choice(ToolSet& set, bool clean) {
    if (set.choice == ToolChoice::none) {
        set.tools.clear();
    } else if (set.choice == ToolChoice::required) {
        if (set.tools.empty() && clean) return fail("tool_choice: required needs at least one tool in the request");
        if (set.tools.size() == 1) set.forced = set.tools[0].name;
    } else if (set.choice == ToolChoice::named) {
        if (clean && std::none_of(set.tools.begin(), set.tools.end(), [&](const Tool& t) { return t.name == set.forced; }))
            return fail("tool_choice: the request has no tool named '{}'", dialects::head(set.forced, kShown));
    }
    return {};
}

}  // namespace

Result<ToolSet> read_tools(const Value& chat_request, Api api, const dialects::ResponsesInfo& sent) {
    ToolSet set;
    if (const Value& parallel = chat_request["parallel_tool_calls"]; !parallel.is_null()) {
        if (!parallel.is_bool()) return fail("parallel_tool_calls: expected a boolean, not {}", brief(parallel, kShown));
        set.parallel = parallel.as_bool();
    }
    const Value& choice = chat_request["tool_choice"];
    if (const Value& one = choice["disable_parallel_tool_use"]; !one.is_null()) {   // Anthropic's way to say it
        if (!one.is_bool())
            return fail("tool_choice.disable_parallel_tool_use: expected a boolean, not {}", brief(one, kShown));
        if (one.as_bool()) set.parallel = false;
    }
    const bool clean = read_list(chat_request["tools"], api, sent, set.tools);
    NIBBLER_TRY(read_choice(choice, set));
    NIBBLER_TRY(check_choice(set, clean));
    for (Tool& tool : set.tools) {
        const Value& strict = tool.function["strict"];
        if (strict.is_null()) continue;
        if (!strict.is_bool()) return fail("{}.strict: expected a boolean, not {}", tool.field, brief(strict, kShown));
        tool.strict = strict.as_bool();
    }
    return set;
}

std::string_view error_field(std::string_view message) {
    const std::string_view field = message.substr(0, message.find(": "));
    return field.starts_with("tool_choice.") ? "tool_choice" : field;
}

}  // namespace nibbler::api
