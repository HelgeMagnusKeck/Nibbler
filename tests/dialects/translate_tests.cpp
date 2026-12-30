// translate_tests.cpp - Anthropic Messages and OpenAI Responses requests as chat requests (server/dialects/translate.h):
// what each field becomes, every refusal with the field it names, and that one conversation gives the same messages
// through both APIs.
#include <iterator>

#include "server/dialects/translate.h"
#include "server/dialects/values.h"
#include "tests/dialects/check.h"

using namespace nibbler;
using namespace nibbler::dialects;
using namespace nibbler::test;

namespace {

std::expected<std::string, Refusal> translate(Api api, const json::Value& request, ResponsesInfo& info) {
    return api == Api::messages ? messages_to_chat(request) : responses_to_chat(request, info);
}

struct Case {
    const char* what;
    Api api;
    const char* request;
    const char* chat;   // the chat request, compact
};

constexpr Case kCases[] = {
    {"messages: strings", Api::messages,
     R"({"model": "m", "max_tokens": 10, "stream": true, "system": "be brief", "messages": [{"role": "user", "content": "h\u00ed"}]})",
     R"({"model":"m","stream":true,"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hí"}],)"
     R"("max_tokens":10})"},
    {"messages: nothing at all", Api::messages, "{}", R"({"messages":[]})"},
    {"messages: empty system prompts", Api::messages, R"({"system": "", "messages": []})", R"({"messages":[]})"},
    {"messages: a single block instead of a list", Api::messages,
     R"({"system": {"type": "text", "text": "s"}, "messages": [{"role": "user", "content": {"type": "text", "text": "a"}}]})",
     R"({"messages":[{"role":"system","content":[{"type":"text","text":"s"}]},)"
     R"({"role":"user","content":[{"type":"text","text":"a"}]}]})"},
    {"messages: thinking alone, and a message with nothing to read", Api::messages,
     R"({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "a"}, {"type": "thinking", "thinking": "b"}]},)"
     R"( {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}]}, {"role": "user", "content": null}]})",
     R"({"messages":[{"role":"assistant","content":"","reasoning_content":"ab"}]})"},
    {"messages: pictures", Api::messages,
     R"({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},)"
     R"( {"type": "image", "source": {"type": "url", "url": "http://a/b.png"}}, {"type": "video_url", "video_url": {"url": "u"}}]},)"
     R"( {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [{"type": "image", "source": {"type": "base64",)"
     R"( "data": "B"}}]}]}]})",
     R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},)"
     R"({"type":"image_url","image_url":{"url":"http://a/b.png"}},{"type":"video_url","video_url":{"url":"u"}}]},)"
     R"({"role":"tool","tool_call_id":"t","content":[{"type":"image_url","image_url":{"url":"data:;base64,B"}}]}]})"},
    {"messages: tools", Api::messages,
     R"({"messages": [], "tools": [{"name": "a", "description": "A.", "input_schema": {"type": "object"}, "strict": true},)"
     R"( {"name": "b", "input_schema": {}, "strict": false}, {"name": "c"}], "tool_choice": {"type": "tool", "name": "a"}})",
     R"({"messages":[],"tools":[{"type":"function","function":{"name":"a","description":"A.","parameters":{"type":"object"},"strict":true}},)"
     R"({"type":"function","function":{"name":"b","description":"","parameters":{}}},)"
     R"({"type":"function","function":{"name":"c","description":"","parameters":{}}}],"tool_choice":{"type":"function","function":{"name":"a"}}})"},
    {"messages: one call at most", Api::messages,
     R"({"messages": [], "parallel_tool_calls": true, "tool_choice": {"type": "any", "disable_parallel_tool_use": true}})",
     R"({"messages":[],"tool_choice":"required","parallel_tool_calls":false})"},
    {"messages: the model may call", Api::messages, R"({"messages": [], "tool_choice": {"type": "auto"}})",
     R"({"messages":[],"tool_choice":"auto"})"},
    {"responses: a named tool", Api::responses, R"({"input": "x", "tool_choice": {"type": "function", "name": "f"}})",
     R"({"messages":[{"role":"user","content":"x"}],"tool_choice":{"type":"function","function":{"name":"f"}}})"},
    {"messages: an answer format", Api::messages,
     R"({"messages": [], "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}, "output_format": {"type": "x"}})",
     R"({"messages":[],"response_format":{"type":"json_schema","schema":{"type":"object"}}})"},
    {"messages: an answer format under its older name", Api::messages,
     R"({"messages": [], "output_format": {"type": "json_schema", "schema": {}}})",
     R"({"messages":[],"response_format":{"type":"json_schema","schema":{}}})"},
    {"messages: the fields that go over", Api::messages,
     R"({"messages": [], "temperature": 0.5, "top_p": 0.9, "top_k": 40, "min_p": 0.1, "seed": 3, "cache_salt": "s", "cache_prompt": false,)"
     R"( "service_tier": "flex", "metadata": {"user_id": "u"}, "stop_sequences": ["a", "b", "c", "d", "e"], "repeat_penalty": 1.1})",
     R"({"cache_salt":"s","cache_prompt":false,"service_tier":"flex","temperature":0.5,"top_p":0.9,"top_k":40,"min_p":0.1,"seed":3,)"
     R"("repeat_penalty":1.1,"messages":[],"stop_sequences":["a","b","c","d","e"]})"},
    {"messages: thinking switched off", Api::messages,
     R"({"messages": [], "thinking": {"type": "disabled"}, "output_config": {"effort": "high"}})",
     R"({"messages":[],"reasoning_effort":"none"})"},
    {"messages: an effort", Api::messages,
     R"({"messages": [], "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}})",
     R"({"messages":[],"reasoning_effort":"max"})"},
    {"messages: a budget for the thinking", Api::messages,
     R"({"messages": [], "thinking": {"type": "enabled", "budget_tokens": 2048}})",
     R"({"messages":[],"reasoning_effort":"low","effort_from_budget":true,"thinking":{"type":"enabled","budget_tokens":2048}})"},
    {"messages: a larger one", Api::messages, R"({"messages": [], "thinking": {"budget_tokens": 8192}})",
     R"({"messages":[],"reasoning_effort":"medium","effort_from_budget":true,"thinking":{"budget_tokens":8192}})"},
    {"messages: a large one", Api::messages, R"({"messages": [], "thinking": {"budget_tokens": 8193}})",
     R"({"messages":[],"reasoning_effort":"high","effort_from_budget":true,"thinking":{"budget_tokens":8193}})"},

    {"responses: strings", Api::responses, R"({"model": "m", "instructions": "be brief", "input": "hi", "max_output_tokens": 9})",
     R"({"model":"m","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],"max_tokens":9})"},
    {"responses: leading system texts become one", Api::responses,
     R"({"instructions": "a", "input": [{"type": "message", "role": "developer", "content": "b"}, {"role": "system", "content": "c"},)"
     R"( {"role": "user", "content": "d"}, {"role": "system", "content": "e"}]})",
     R"({"messages":[{"role":"system","content":"a\n\nb\n\nc"},{"role":"user","content":"d"},{"role":"system","content":"e"}]})"},
    {"responses: a system message of parts stays apart", Api::responses,
     R"({"instructions": "a", "input": [{"role": "system", "content": [{"type": "input_text", "text": "b"}]}]})",
     R"({"messages":[{"role":"system","content":"a"},{"role":"system","content":[{"type":"text","text":"b"}]}]})"},
    {"responses: every kind of part", Api::responses,
     R"({"input": [{"role": "user", "content": ["p", {"type": "input_text", "text": "q"}, {"type": "input_image", "image_url": "data:x", "detail": "low"},)"
     R"( {"type": "input_image", "image_url": {"url": "data:y"}}, {"type": "video_url", "video_url": {"url": "v"}}]},)"
     R"( {"role": "assistant", "content": [{"type": "output_text", "text": "a"}, {"type": "refusal", "refusal": "no"}]}]})",
     R"({"messages":[{"role":"user","content":[{"type":"text","text":"p"},{"type":"text","text":"q"},)"
     R"({"type":"image_url","image_url":{"url":"data:x"}},{"type":"input_image","image_url":{"url":"data:y"}},)"
     R"({"type":"video_url","video_url":{"url":"v"}}]},)"
     R"({"role":"assistant","content":[{"type":"text","text":"a"},{"type":"text","text":"no"}]}]})"},
    {"responses: one turn of the model from its items, then the next one", Api::responses,
     R"({"input": [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": "t1"}]}, {"role": "assistant", "content": "a"},)"
     R"( {"type": "function_call", "call_id": "1", "name": "f", "arguments": "{\"x\": 1}"},)"
     R"( {"type": "function_call", "call_id": "2", "name": "f", "arguments": ""},)"
     R"( {"type": "reasoning", "content": [{"type": "text", "text": "t2"}]}, {"type": "function_call", "name": "g", "arguments": "oops"},)"
     R"( {"type": "function_call", "name": "g", "arguments": "[1]"}]})",
     R"({"messages":[{"role":"assistant","content":"a","reasoning_content":"t1","tool_calls":[)"
     R"({"id":"1","type":"function","function":{"name":"f","arguments":{"x":1}}},{"id":"2","type":"function","function":{"name":"f","arguments":{}}}]},)"
     R"({"role":"assistant","content":"","reasoning_content":"t2","tool_calls":[)"
     R"({"type":"function","function":{"name":"g","arguments":{"arguments":"oops"}}},)"
     R"({"type":"function","function":{"name":"g","arguments":{"arguments":[1]}}}]}]})"},
    {"responses: thinking nobody follows up is dropped", Api::responses,
     R"({"input": [{"type": "reasoning", "content": [{"type": "text", "text": "t"}]}, {"role": "user", "content": "u"},)"
     R"( {"type": "function_call", "name": "f", "arguments": {"a": 1}}, {"type": "reasoning", "encrypted_content": "somebody else's"}]})",
     R"({"messages":[{"role":"user","content":"u"},{"role":"assistant","content":"",)"
     R"("tool_calls":[{"type":"function","function":{"name":"f","arguments":{"a":1}}}]}]})"},
    {"responses: results in the order of their calls", Api::responses,
     R"({"input": [{"type": "function_call", "call_id": "1", "name": "f"}, {"type": "custom_tool_call", "call_id": "2", "name": "c", "input": "raw"},)"
     R"( {"type": "function_call_output", "call_id": "9", "output": "nine"}, {"type": "custom_tool_call_output", "call_id": "2", "output": "two"},)"
     R"( {"type": "function_call_output", "output": "nobody"}, {"type": "function_call_output", "call_id": "1", "output": {"a": [1, "ü"]}},)"
     R"( {"type": "function_call_output", "call_id": "1", "output": {"type": "input_image", "image_url": "data:z"}}]})",
     R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":{}}},)"
     R"({"id":"2","type":"function","function":{"name":"c","arguments":{"input":"raw"}}}]},)"
     R"({"role":"tool","content":"{\"a\": [1, \"ü\"]}","tool_call_id":"1"},)"
     R"({"role":"tool","content":[{"type":"image_url","image_url":{"url":"data:z"}}],"tool_call_id":"1"},)"
     R"({"role":"tool","content":"two","tool_call_id":"2"},{"role":"tool","content":"nine","tool_call_id":"9"},)"
     R"({"role":"tool","content":"nobody"}]})"},
    {"responses: tools", Api::responses,
     R"({"input": "x", "tools": [{"type": "web_search"}, {"type": "function", "name": "f", "parameters": {"type": "object"}, "strict": true},)"
     R"( {"type": "function", "name": "g", "description": "G", "parameters": {}, "strict": false}], "tool_choice": "required", "parallel_tool_calls": false})",
     R"({"parallel_tool_calls":false,"messages":[{"role":"user","content":"x"}],"tools":[)"
     R"({"type":"function","function":{"name":"f","description":"","parameters":{"type":"object"},"strict":true}},)"
     R"({"type":"function","function":{"name":"g","description":"G","parameters":{"type":"object","properties":{}}}}],"tool_choice":"required"})"},
    {"responses: custom tools and namespaces", Api::responses,
     R"({"input": [{"type": "function_call", "namespace": "ns", "name": "p", "arguments": "{}"}], "tools": [)"
     R"({"type": "custom", "name": "c", "description": "C", "strict": 1, "format": {"type": "grammar", "syntax": "lark", "definition": "start: x"}},)"
     R"( {"type": "namespace", "name": "ns", "description": "N", "tools": [{"name": "p", "description": "P"}, {"type": "custom", "name": "q"}]}]})",
     R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"ns.p","arguments":{}}}]}],"tools":[)"
     R"({"type":"function","function":{"name":"c","description":"C\n\nThe input must follow this lark grammar:\nstart: x",)"
     R"("parameters":{"type":"object","properties":{"input":{"type":"string","description":"the raw input"}},"required":["input"]}}},)"
     R"({"type":"function","function":{"name":"ns.p","description":"N\n\nP","parameters":{"type":"object","properties":{}}}},)"
     R"({"type":"function","function":{"name":"ns.q","description":"N",)"
     R"("parameters":{"type":"object","properties":{"input":{"type":"string","description":"the raw input"}},"required":["input"]}}}]})"},
    {"responses: only tools that cannot run here", Api::responses, R"({"input": "x", "tools": [{"type": "web_search"}]})",
     R"({"messages":[{"role":"user","content":"x"}]})"},
    {"responses: effort, stop strings and a format", Api::responses,
     R"({"input": "x", "reasoning": {"effort": "low", "summary": "auto"}, "stop": ["s"], "text": {"format": {"type": "json_schema", "name": "n",)"
     R"( "schema": {"type": "object"}, "strict": true}}, "include": ["reasoning.encrypted_content"], "store": false})",
     R"({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"low","stop":["s"],)"
     R"("response_format":{"type":"json_schema","name":"n","schema":{"type":"object"},"strict":true}})"},
    {"responses: plain text as the format", Api::responses,
     R"({"input": "x", "text": {"format": {"type": "text"}, "verbosity": "low"}, "reasoning": null, "max_output_tokens": null})",
     R"({"messages":[{"role":"user","content":"x"}]})"},
};

struct RefusalCase {
    Api api;
    const char* request;
    const char* message;   // its beginning
    const char* param;
    const char* code;
};

constexpr RefusalCase kRefusals[] = {
    {Api::messages, R"({"messages": 5})", "messages must be a list of objects", "", ""},
    {Api::messages, R"({"messages": [5]})", "messages must be a list of objects", "", ""},
    {Api::messages, R"({"messages": [{"content": "x"}]})", "each message must have a string role", "", ""},
    {Api::messages, R"({"messages": [{"role": "user", "content": 5}]})", "message content must be a string, list, or object", "", ""},
    {Api::messages, R"({"messages": [{"role": "user", "content": [5]}]})", "message content blocks must be objects", "", ""},
    {Api::messages, R"({"messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}]})", "content text must be a string", "", ""},
    {Api::messages, R"({"messages": [{"role": "user", "content": [{"type": "document"}]}]})", "documents are not served", "", ""},
    {Api::messages, R"({"messages": [{"role": "user", "content": [{"type": "thinking", "thinking": 5}]}]})",
     "thinking block must have a string thinking field", "", ""},
    {Api::messages, R"({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64"}}]}]})",
     "image source: data must be a base64 string", "", ""},
    {Api::messages, R"({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "", "media_type": 1}}]}]})",
     "image source: media_type must be a string", "", ""},
    {Api::messages, R"({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url"}}]}]})",
     "image source: url must be a string", "", ""},
    {Api::messages, R"({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "file"}}]}]})",
     "image source type 'file' needs the Files API", "", ""},
    {Api::messages, R"({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "ftp"}}]}]})",
     "image source type must be base64 or url, not \"ftp\"", "", ""},
    {Api::messages, R"({"system": 5})", "content must be a string, list, or object", "", ""},
    {Api::messages, R"({"tools": 5})", R"(tools must be a list of tool objects, each {"name": ..., "input_schema": {...}})", "", ""},
    {Api::messages, R"({"tools": [{"name": "a"}, {"input_schema": {}}]})", "tools[1] has no name", "", ""},
    {Api::messages, R"({"tools": [{"name": "a", "input_schema": "x"}]})", R"(tools[0] (a): "input_schema" must be an object)", "", ""},
    {Api::messages, R"({"tools": [{"name": "a", "strict": 1}]})", "tools[0].strict must be a boolean", "tools[0].strict", ""},
    {Api::messages, R"({"stop_sequences": "x"})", "stop_sequences must be a list of strings", "", ""},
    {Api::messages, R"({"stop_sequences": ["x", 1]})", "stop_sequences must be a list of strings", "", ""},

    {Api::responses, R"({"input": "x", "previous_response_id": "r"})", "this server keeps no responses", "previous_response_id", "unsupported_parameter"},
    {Api::responses, R"({"input": "x", "conversation": {"id": "c"}})", "this server keeps no conversations", "conversation", "unsupported_parameter"},
    {Api::responses, R"({"input": "x", "background": true})", "background responses are not supported", "background", "unsupported_parameter"},
    {Api::responses, R"({"input": "x", "prompt": {"id": "p"}})", "stored prompt templates are not supported", "prompt", "unsupported_parameter"},
    {Api::responses, R"({"input": "x", "max_output_tokens": 0})", "max_output_tokens must be a positive whole number", "max_output_tokens", ""},
    {Api::responses, R"({"input": "x", "reasoning": "high"})", "reasoning must be an object", "reasoning", ""},
    {Api::responses, R"({"input": "x", "top_logprobs": 21})", "top_logprobs must be a whole number from 0 to 20", "top_logprobs", ""},
    {Api::responses, R"({"instructions": 5, "input": "x"})", "expected a string or an array of content parts", "instructions", ""},
    {Api::responses, "{}", "input is required", "input", "missing_required_parameter"},
    {Api::responses, R"({"input": 5})", "input must be a string or an array of input items", "input", ""},
    {Api::responses, R"({"input": ["x"]})", "expected an input item object", "input[0]", ""},
    {Api::responses, R"({"input": [{"role": "robot"}]})", "unknown message role \"robot\"", "input[0].role", ""},
    {Api::responses, R"({"input": [{"role": "user", "content": 5}]})", "expected a string or an array", "input[0].content", ""},
    {Api::responses, R"({"input": [{"role": "user", "content": [5]}]})", "expected a content part object", "input[0].content[0]", ""},
    {Api::responses, R"({"input": [{"role": "user", "content": [{"type": "input_text", "text": 5}]}]})", "text must be a string",
     "input[0].content[0].text", ""},
    {Api::responses, R"({"input": [{"role": "user", "content": [{"type": "refusal", "refusal": 5}]}]})", "refusal must be a string",
     "input[0].content[0].refusal", ""},
    {Api::responses, R"({"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "f"}]}]})",
     "input_image with a file_id needs stored files", "input[0].content[0].file_id", "unsupported_parameter"},
    {Api::responses, R"({"input": [{"role": "user", "content": [{"type": "input_image"}]}]})", "input_image needs image_url",
     "input[0].content[0].image_url", ""},
    {Api::responses, R"({"input": [{"role": "user", "content": [{"type": "input_file"}]}]})", "files are not served", "input[0].content[0]",
     "unsupported_parameter"},
    {Api::responses, R"({"input": [{"role": "user", "content": [{"type": "smell"}]}]})", "content parts of type 'smell' are not supported",
     "input[0].content[0].type", "unsupported_parameter"},
    {Api::responses, R"({"input": [{"type": "reasoning", "content": "x"}]})", "reasoning content must be an array", "input[0].content", ""},
    {Api::responses, R"({"input": [{"type": "reasoning", "content": [{"type": "text", "text": 1}]}]})", "reasoning text must be a string",
     "input[0].content[0].text", ""},
    {Api::responses, R"({"input": [{"type": "function_call"}]})", "a function_call needs a name", "input[0].name", ""},
    {Api::responses, R"({"input": [{"type": "function_call", "name": "f", "namespace": 5}]})", "namespace must be a string", "input[0].namespace", ""},
    {Api::responses, R"({"input": [{"type": "function_call", "name": "f", "call_id": 5}]})", "call_id must be a string", "input[0].call_id", ""},
    {Api::responses, R"({"input": [{"type": "function_call", "name": "f", "arguments": 5}]})", "function_call arguments must be a JSON string",
     "input[0].arguments", ""},
    {Api::responses, R"({"input": [{"type": "function_call_output", "call_id": 5}]})", "call_id must be a string", "input[0].call_id", ""},
    {Api::responses, R"({"input": [{"type": "function_call_output", "output": 5}]})", "expected a string or an array", "input[0].output", ""},
    {Api::responses, R"({"input": [{"type": "item_reference", "id": "x"}]})", "item references need stored responses", "input[0]", "unsupported_parameter"},
    {Api::responses, R"({"input": [{"type": "computer_call"}]})", "input items of type \"computer_call\" are not supported", "input[0].type",
     "unsupported_parameter"},
    {Api::responses, R"({"input": "x", "tools": {"a": 1}})", "tools must be an array", "tools", ""},
    {Api::responses, R"({"input": "x", "tools": [5]})", "expected a tool object", "tools[0]", ""},
    {Api::responses, R"({"input": "x", "tools": [{"name": "f"}]})", "a tool needs a type", "tools[0].type", ""},
    {Api::responses, R"({"input": "x", "tools": [{"type": "function"}]})", "a tool needs a name", "tools[0].name", ""},
    {Api::responses, R"({"input": "x", "tools": [{"type": "function", "name": "f", "description": 5}]})", "tool description must be a string",
     "tools[0].description", ""},
    {Api::responses, R"({"input": "x", "tools": [{"type": "function", "name": "f", "parameters": []}]})", "tool \"f\": \"parameters\" must be an object",
     "tools[0].parameters", ""},
    {Api::responses, R"({"input": "x", "tools": [{"type": "function", "name": "f", "strict": "yes"}]})", "tool \"f\": strict must be a boolean",
     "tools[0].strict", ""},
    {Api::responses, R"({"input": "x", "tools": [{"type": "custom", "name": "f", "format": {"type": "grammar", "definition": 5}}]})",
     "custom tool grammar definition and syntax must be strings", "tools[0].format", ""},
    {Api::responses, R"({"input": "x", "tools": [{"type": "namespace"}]})", "a namespace needs a name", "tools[0].name", ""},
    {Api::responses, R"({"input": "x", "tools": [{"type": "namespace", "name": "n", "description": 5}]})", "namespace description must be a string",
     "tools[0].description", ""},
    {Api::responses, R"({"input": "x", "tools": [{"type": "namespace", "name": "n", "tools": 5}]})", "namespace tools must be an array",
     "tools[0].tools", ""},
    {Api::responses, R"({"input": "x", "tools": [{"type": "namespace", "name": "n", "tools": [{"type": "namespace"}]}]})",
     "a namespace holds function tools", "tools[0].tools[0]", ""},
    {Api::responses, R"({"input": "x", "text": "x"})", "text must be an object", "text", ""},
    {Api::responses, R"({"input": "x", "text": {"format": "x"}})", "text.format must be an object", "text.format", ""},
    {Api::responses, R"({"input": "x", "text": {"format": {"type": "yaml"}}})", "text.format.type must be text, json_object or json_schema",
     "text.format.type", ""},
};

void tables() {
    for (const Case& c : kCases) {
        const Json request(c.request);
        ResponsesInfo info;
        const auto got = translate(c.api, request.root(), info);
        if (check(got.has_value(), c.what)) expect(*got, c.chat, c.what);
        else std::printf("    refused: %s\n", got.error().message.c_str());
    }
    for (const RefusalCase& c : kRefusals) {
        const Json request(c.request);
        ResponsesInfo info;
        const auto got = translate(c.api, request.root(), info);
        if (!check(!got, std::string("is refused: ") + c.request)) continue;
        const Refusal& r = got.error();
        check(r.message.starts_with(c.message), std::string("the sentence for ") + c.request + ": " + r.message);
        expect(r.param + "|" + r.code, std::string(c.param) + "|" + c.code, std::string("param and code for ") + c.request);
    }
    std::printf("%zu translations, %zu refusals\n", std::size(kCases), std::size(kRefusals));
}

// A conversation of an agent, as each API writes it, is the same conversation.
void same_conversation() {
    const Json messages(R"({"system": [{"type": "text", "text": "sys"}], "messages": [
        {"role": "user", "content": [{"type": "text", "text": "read both"}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "I read.", "signature": ""}, {"type": "text", "text": "Reading."},
            {"type": "tool_use", "id": "a", "name": "read", "input": {"path": "x", "n": [1, 2.5]}}, {"type": "tool_use", "id": "b", "name": "read", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "one"},
            {"type": "tool_result", "tool_use_id": "b", "content": [{"type": "text", "text": "two"}]}, {"type": "text", "text": "go on"}]}]})");
    const Json responses(R"({"input": [{"role": "system", "content": [{"type": "input_text", "text": "sys"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "read both"}]},
        {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "I read."}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Reading."}]},
        {"type": "function_call", "call_id": "a", "name": "read", "arguments": "{\"path\": \"x\", \"n\": [1, 2.5]}"},
        {"type": "function_call", "call_id": "b", "name": "read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "b", "output": [{"type": "input_text", "text": "two"}]},
        {"type": "function_call_output", "call_id": "a", "output": "one"},
        {"role": "user", "content": [{"type": "input_text", "text": "go on"}]}]})");
    ResponsesInfo info;
    const auto a = messages_to_chat(messages.root()), b = responses_to_chat(responses.root(), info);
    if (!check(a && b, "the conversation is translated")) return;
    // The members of a message may stand in another order.
    const auto plain = [](const std::string& chat) {
        const Json doc(chat);
        std::string s;
        for (const json::Value& m : doc["messages"].items())
            for (const char* member : {"role", "tool_call_id", "reasoning_content", "content", "tool_calls"})
                s += compact(m[member]) + " ";
        return s;
    };
    expect(plain(*a), plain(*b), "one conversation, the same messages through both APIs");
    check(Json(*a)["messages"].size() == 6, "system, user, assistant, two results, user");
}

void found_out() {
    const Json request(R"({"input": "x", "include": ["x", "reasoning.encrypted_content"], "tools": [{"type": "web_search"},
        {"type": "function", "name": "f"}, {"type": "custom", "name": "c"}, {"type": "namespace", "name": "ns", "tools": [
        {"type": "function", "name": "p"}, {"type": "custom", "name": "q"}]}]})");
    ResponsesInfo info;
    info.tools.resize(3);   // of an earlier request
    check(responses_to_chat(request.root(), info).has_value(), "tools of every kind");
    std::string s;
    for (const ResponsesTool& t : info.tools)
        s += t.flat + "," + t.ns + "," + t.name + "," + (t.custom ? "custom," : "function,") + t.field + ";";
    expect(s, "f,,f,function,tools[1];c,,c,custom,tools[2];ns.p,ns,p,function,tools[3].tools[0];ns.q,ns,q,custom,tools[3].tools[1];",
          "every tool's names and place");
    check(info.encrypted, "encrypted thinking is asked for");
    const Json other(R"({"input": "x"})");
    check(responses_to_chat(other.root(), info).has_value() && info.tools.empty() && !info.encrypted, "a new request starts afresh");
}

void encrypted_reasoning() {
    for (const std::string text : {"", "a", "ab", "abc", "abcd", "\"\\\n\t ü€😀 </think>"}) {
        const std::string sealed = encrypt_reasoning(text);
        std::string back = "unchanged";
        check(decrypt_reasoning(sealed, back) && back == text, "encrypted thinking comes back: " + text);
        check(sealed.find(' ') == sealed.npos, "without blanks");
        for (const size_t n : {1u, 2u, 3u}) {
            std::string kept = "unchanged";
            check(!decrypt_reasoning(std::string_view(sealed).substr(0, sealed.size() - n), kept) && kept == "unchanged",
                  "a cut one does not");
        }
    }
    std::string text;
    check(!decrypt_reasoning("gAAAAABo", text) && !decrypt_reasoning("", text), "another server's is none of ours");

    const Json good(R"({"input": [{"role": "user", "content": "u"}, {"type": "reasoning", "summary": [], "encrypted_content": ")" +
                    encrypt_reasoning("deep") + R"("}, {"role": "assistant", "content": "a"}]})");
    ResponsesInfo info;
    const auto chat = responses_to_chat(good.root(), info);
    check(chat && chat->find(R"({"role":"assistant","content":"a","reasoning_content":"deep"})") != chat->npos,
          "it is the thinking of the turn that follows");
    const Json damaged(R"({"input": [{"type": "reasoning", "encrypted_content": ")" + encrypt_reasoning("deep").substr(0, 13) + R"("}]})");
    const auto refused = responses_to_chat(damaged.root(), info);
    check(!refused && refused.error().param == "input[0].encrypted_content" && refused.error().code == "invalid_encrypted_content",
          "a damaged one is refused");
}

void billing_header() {
    const auto pinned = [](std::string_view in, std::string_view want, std::string_view what) {
        expect(pin_billing_header(in), want, what);
    };
    pinned("x-anthropic-billing-header: cc_version=2.1.14.d8a; cc_entrypoint=cli; cch=01f3a;\nYou are",
           "x-anthropic-billing-header: cc_version=2.1.14.fff; cc_entrypoint=cli; cch=fffff;\nYou are", "what varies is pinned");
    pinned("x-anthropic-billing-header: cc_version=2.1.14; cch=;", "x-anthropic-billing-header: cc_version=2.1.14; cch=;",
           "a version of three parts and an empty checksum stay");
    pinned("You are cch=123;", "You are cch=123;", "another prompt stays");
    pinned("x-anthropic-billing-header: cch=12345678901234567;", "x-anthropic-billing-header: cch=12345678901234567;",
           "too long for a checksum");
    pinned("x-anthropic-billing-header: cch=12", "x-anthropic-billing-header: cch=12", "a header that does not end");
    const std::string far = "x-anthropic-billing-header:" + std::string(200, ' ') + "cch=123; cc_version=1.2.3.4;";
    pinned(far, far, "far behind the header it is the prompt's own text");

    const auto system_of = [](const char* system) {
        const Json request(std::string(R"({"messages": [], "system": )") + system + "}");
        const auto chat = messages_to_chat(request.root());
        return chat ? compact(Json(*chat)["messages"][size_t{0}]["content"]) : "refused";
    };
    expect(system_of(R"("x-anthropic-billing-header: cch=abc; hi")"), R"("x-anthropic-billing-header: cch=fff; hi")", "in a plain text");
    expect(system_of(R"([{"type": "text", "text": "x-anthropic-billing-header: cch=abc; hi"}])"),
          R"("x-anthropic-billing-header: cch=fff; hi")", "in the only block");
    expect(system_of(R"([{"type": "text", "text": "x-anthropic-billing-header: cch=abc;"}, {"type": "text", "text": "b"}])"),
          R"([{"type":"text","text":"x-anthropic-billing-header: cch=abc;"},{"type":"text","text":"b"}])", "not beside other blocks");
}

void values() {
    const Json v(R"([null, false, 0, 0.0, "", [], {}, true, 1, -0.5, "0", [0], {"a": null}, 123456789012345678901234567890])");
    for (size_t i = 0; i < v.root().size(); ++i) check(truthy(v.root()[i]) == (i >= 7), "truthy, value " + std::to_string(i));
    expect(head("aü€", 6), "aü€", "a text that fits");
    expect(head("aü€", 5), "aü", "cut between characters");
    expect(head("aü€", 2), "a", "also before the second one");
    const Json long_text("\"" + std::string(50, 'x') + "ü\"");
    expect(brief(long_text.root(), 80), "\"" + std::string(50, 'x') + "ü\"", "a value that fits");
    expect(brief(long_text.root(), 20), "\"" + std::string(16, 'x') + "...", "a value cut short");
    const Json accents("\"" + std::string("üüüüüüüüüüüü") + "\"");
    expect(brief(accents.root(), 13), "\"üüüü...", "and never inside a character");
}

}  // namespace

int main() {
    tables();
    same_conversation();
    found_out();
    encrypted_reasoning();
    billing_header();
    values();
    return report();
}
