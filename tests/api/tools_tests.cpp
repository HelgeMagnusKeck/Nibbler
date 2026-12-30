// tools_tests.cpp - what a request says about tools (server/api/tools.h): the offered functions and where they stand in
// the request, tool_choice in every form, the number of calls, and every refusal.
#include "server/api/tools.h"

#include "tests/dialects/check.h"

using namespace nibbler;
using namespace nibbler::api;
using namespace nibbler::test;
using dialects::Api;

namespace {

// A tool set on one line: the choice, the forced tool, the number of calls and each tool.
std::string show(const Result<ToolSet>& r) {
    if (!r) return "error: " + r.error().message;
    static constexpr const char* kChoices[] = {"automatic", "none", "required", "named"};
    std::string s = kChoices[static_cast<int>(r->choice)];
    if (!r->forced.empty()) s += "(" + r->forced + ")";
    if (r->must_call()) s += " must";
    if (r->one_call()) s += " one";
    for (const Tool& t : r->tools) {
        s += " | " + std::string(t.name) + " " + t.field + " " + t.schema_field + " ";
        s += t.parameters ? compact(*t.parameters) : "-";
        if (t.strict) s += " strict";
    }
    return s;
}

const std::string kTwo = R"("tools": [{"type": "function", "function": {"name": "a", "description": "A", "parameters": {"x": 1}, "strict": true}},
                             {"name": "b", "parameters": null, "strict": null}])";
const std::string kTwoShown = " | a tools[0].function tools[0].function.parameters {\"x\":1} strict | b tools[1] tools[1].parameters -";
const std::string kOne = R"("tools": [{"type": "function", "function": {"name": "a"}}])";
const std::string kOneShown = " | a tools[0].function tools[0].function.parameters -";

void chat() {
    struct Case {
        std::string request, want;
    };
    const Case cases[] = {
        {"{}", "automatic"},
        {R"({"tools": null, "tool_choice": null, "parallel_tool_calls": null})", "automatic"},
        {R"({"tools": []})", "automatic"},
        {"{" + kTwo + "}", "automatic" + kTwoShown},
        {"{" + kTwo + R"(, "tool_choice": "auto", "parallel_tool_calls": true})", "automatic" + kTwoShown},
        {"{" + kTwo + R"(, "tool_choice": {"type": "auto"}, "parallel_tool_calls": false})", "automatic one" + kTwoShown},
        {"{" + kTwo + R"(, "tool_choice": "none"})", "none"},
        {"{" + kTwo + R"(, "tool_choice": {"type": "none"}})", "none"},
        {"{" + kTwo + R"(, "tool_choice": "required"})", "required must" + kTwoShown},
        {"{" + kTwo + R"(, "tool_choice": "any"})", "required must" + kTwoShown},
        {"{" + kTwo + R"(, "tool_choice": {"type": "any", "disable_parallel_tool_use": true}})", "required must one" + kTwoShown},
        {"{" + kTwo + R"(, "tool_choice": {"type": "required", "disable_parallel_tool_use": false}})", "required must" + kTwoShown},
        {"{" + kOne + R"(, "tool_choice": "required"})", "required(a) must" + kOneShown},
        {"{" + kTwo + R"(, "tool_choice": {"type": "function", "function": {"name": "b"}}})", "named(b) must one" + kTwoShown},
        {"{" + kTwo + R"(, "tool_choice": {"type": "function", "name": "a"}})", "named(a) must one" + kTwoShown},
        {"{" + kTwo + R"(, "tool_choice": {"type": "tool", "name": "a"}})", "named(a) must one" + kTwoShown},
        {R"({"tools": [{"name": "ns.a"}], "tool_choice": {"type": "custom", "namespace": "ns", "name": "a"}})",
         "named(ns.a) must one | ns.a tools[0] tools[0].parameters -"},

        {"{" + kTwo + R"(, "parallel_tool_calls": 1})", "error: parallel_tool_calls: expected a boolean, not 1"},
        {"{" + kTwo + R"(, "tool_choice": {"type": "auto", "disable_parallel_tool_use": "no"}})",
         "error: tool_choice.disable_parallel_tool_use: expected a boolean, not \"no\""},
        {"{" + kTwo + R"(, "tool_choice": {"type": "function"}})", "error: tool_choice: a named choice needs the tool's name"},
        {"{" + kTwo + R"(, "tool_choice": {"type": "function", "name": "c"}})", "error: tool_choice: the request has no tool named 'c'"},
        {R"({"tool_choice": "required"})", "error: tool_choice: required needs at least one tool in the request"},
        {"{" + kTwo + R"(, "tool_choice": "sometimes"})",
         "error: tool_choice: unsupported value \"sometimes\"; use auto, none, required (Anthropic: any) or a named tool"},
        {"{" + kTwo + R"(, "tool_choice": 5})",
         "error: tool_choice: unsupported value 5; use auto, none, required (Anthropic: any) or a named tool"},
        {"{" + kTwo + R"(, "tool_choice": {"type": "allowed_tools", "mode": "auto"}})",
         R"(error: tool_choice: unsupported value {"type": "allowed_tools", "mode": "auto"}; use auto, none, required (Anthropic: any) or a named tool)"},
        {R"({"tools": [{"name": "a"}, {"type": "function", "function": {"name": "b", "strict": 1}}]})",
         "error: tools[1].function.strict: expected a boolean, not 1"},
        // nobody can call them, so nothing about them matters
        {R"({"tools": [{"name": "a", "strict": 1}], "tool_choice": "none"})", "none"},

        // The front of the kernel refuses these. Here they are no reason to say something else first.
        {R"({"tools": {"a": 1}, "tool_choice": "required"})", "required must"},
        {R"({"tools": [5, {"type": "function"}, {"name": "b"}], "tool_choice": {"type": "function", "name": "a"}})",
         "named(a) must one | b tools[2] tools[2].parameters -"},
        {R"({"tools": [{"type": "function", "function": 5}]})", "automatic"},
        {R"({"tools": [{"name": "a", "parameters": 5}]})", "automatic | a tools[0] tools[0].parameters -"},
    };
    for (const Case& c : cases) {
        const Json request(c.request);
        expect(show(read_tools(request.root())), c.want, c.request);
    }
    const Json request("{" + kTwo + "}");
    const auto set = read_tools(request.root());
    check(set && set->tools[0].function["description"].as_string() == "A", "the function's own object is there");
}

// Errors and fields name what the client wrote, not what became of it.
void translated() {
    const Json messages(R"({"messages": [], "tools": [{"name": "a", "input_schema": {"type": "object"}, "strict": true}, {"name": "b"}],
                            "tool_choice": {"type": "any", "disable_parallel_tool_use": true}})");
    const auto chat = dialects::messages_to_chat(messages.root());
    if (check(chat.has_value(), "a Messages request")) {
        const Json request(*chat);
        expect(show(read_tools(request.root(), Api::messages)),
              "required must one | a tools[0] tools[0].input_schema {\"type\":\"object\"} strict | b tools[1] tools[1].input_schema {}",
              "tools of a Messages request");
    }
    const Json responses(R"({"input": "x", "tools": [{"type": "web_search"}, {"type": "function", "name": "a", "strict": true}, {"type": "namespace",
                             "name": "ns", "tools": [{"name": "b", "parameters": {"type": "object"}}, {"type": "custom", "name": "c"}]}],
                             "tool_choice": {"type": "function", "namespace": "ns", "name": "b"}})");
    dialects::ResponsesInfo info;
    const auto other = dialects::responses_to_chat(responses.root(), info);
    if (check(other.has_value(), "a Responses request")) {
        const Json request(*other);
        expect(show(read_tools(request.root(), Api::responses, info)),
              "named(ns.b) must one | a tools[1] tools[1].parameters {\"type\":\"object\",\"properties\":{}} strict"
              " | ns.b tools[2].tools[0] tools[2].tools[0].parameters {\"type\":\"object\"}"
              " | ns.c tools[2].tools[1] tools[2].tools[1].parameters "
              "{\"type\":\"object\",\"properties\":{\"input\":{\"type\":\"string\",\"description\":\"the raw input\"}},\"required\":[\"input\"]}",
              "tools of a Responses request");
    }
}

void fields() {
    expect(error_field("tools[1].function.strict: expected a boolean, not \"a: b\""), "tools[1].function.strict", "a tool's field");
    expect(error_field("tool_choice.disable_parallel_tool_use: expected a boolean"), "tool_choice", "inside tool_choice");
    expect(error_field("tool_choice: unsupported value"), "tool_choice", "tool_choice itself");
    expect(error_field("parallel_tool_calls: expected a boolean"), "parallel_tool_calls", "parallel_tool_calls");
}

}  // namespace

int main() {
    chat();
    translated();
    fields();
    return report();
}
