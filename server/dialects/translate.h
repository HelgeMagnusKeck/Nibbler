// translate.h - the two request families that are not OpenAI's chat form, turned into it: Anthropic Messages
// (/v1/messages) and OpenAI Responses (/v1/responses). Behind this the server and the kernels know one kind of request.
// The answers' own shapes are in writer.h. Every function may be called from any thread.
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/json/json.h"

namespace nibbler::dialects {

// The API a client speaks.
enum class Api : uint8_t { chat, completions, messages, responses };

// Why a request is refused: always HTTP 400 with an invalid_request_error.
struct Refusal {
    std::string message;   // one sentence for the client
    std::string param;     // the field it is about, e.g. "input[2].content[0].type"; empty: not named
    std::string code;      // e.g. "unsupported_parameter"; empty: none
};

// A tool of a Responses request. The model knows it by its flat name, "namespace.name" inside a namespace.
struct ResponsesTool {
    std::string flat, ns, name;
    bool custom = false;   // its input is free text: the call's one parameter "input"
    std::string field;     // where it stands in the request: "tools[2]", "tools[2].tools[0]"
};

// What the translation of a Responses request found out and the answer needs again. Owns its texts.
struct ResponsesInfo {
    std::vector<ResponsesTool> tools;   // in the order of the chat request's tools
    bool encrypted = false;             // `include` asks for reasoning.encrypted_content
};

// The most nodes a translated request can need: parse it with ParseOptions::max_nodes set to this, since it can have a
// few more than the request it was made from.
inline constexpr uint32_t kTranslatedNodes = 1u << 24;

// An Anthropic Messages request, also one to count tokens, as the JSON text of a chat completion request. Fields both
// families have keep their names, `stop_sequences` and `thinking` among them.
std::expected<std::string, Refusal> messages_to_chat(const json::Value& request);

// An OpenAI Responses request as the JSON text of a chat completion request. `info` is replaced.
std::expected<std::string, Refusal> responses_to_chat(const json::Value& request, ResponsesInfo& info);

// The thinking as the `encrypted_content` of a Responses reasoning item, which a client that keeps no plain thinking
// sends back with the next request. It is encoded, not secret.
std::string encrypt_reasoning(std::string_view text);
// The reverse. False: not a text of encrypt_reasoning; `text` is unchanged.
bool decrypt_reasoning(std::string_view value, std::string& text);

// Claude Code puts a billing header in front of its system prompt that differs in every request. Returns the prompt
// with the parts that vary replaced by constant ones, so that the conversation cache still finds its beginning.
std::string pin_billing_header(std::string_view system);

}  // namespace nibbler::dialects
