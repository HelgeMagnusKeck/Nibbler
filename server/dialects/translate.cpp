// translate.cpp - Anthropic Messages and OpenAI Responses requests rewritten as chat completion requests (translate.h).
// The rewriting keeps the order and the borders of the texts: what is one part for the client stays one part of the
// message, so the same conversation gives the same prompt through every API and finds the same cached beginning.
#include "server/dialects/translate.h"

#include <algorithm>
#include <format>
#include <span>
#include <utility>

#include "sdk/json/builder.h"
#include "server/dialects/values.h"

namespace nibbler::dialects {

namespace {

using json::Builder;
using json::Value;

// Fields that mean the same in every family and go over as they are.
constexpr std::string_view kSharedFields[] = {
    "model", "stream",
    // about the answer's form and the thinking
    "return_progress", "timings_per_token", "reasoning_budget_tokens", "thinking_budget_tokens", "chat_template_kwargs",
    "enable_thinking", "reasoning_budget",
    // about the cache and the order of the work
    "cache_salt", "cache_prompt", "service_tier", "parallel_tool_calls",
    // about the choice of tokens
    "temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty", "repetition_penalty",
    "repeat_penalty", "repeat_last_n"};

bool refuse(Refusal& r, std::string message, std::string param = {}, std::string code = {}) {
    r = {std::move(message), std::move(param), std::move(code)};
    return false;
}

std::string at(std::string_view list, size_t index) {
    return std::string(list) + "[" + std::to_string(index) + "]";
}

std::string_view type_name(const Value& v) {
    switch (v.type()) {
        case json::Type::null: return "NoneType";
        case json::Type::boolean: return "bool";
        case json::Type::number: return v.is_integer() ? "int" : "float";
        case json::Type::string: return "str";
        case json::Type::array: return "list";
        default: return "dict";
    }
}

void shared_fields(Builder& j, const Value& request, std::string_view but = {}) {
    for (const std::string_view name : kSharedFields)
        if (const Value* v = request.find(name); v && name != but) j.key(name).value(*v);
}

bool is_media(std::string_view type) {
    return type == "image_url" || type == "input_image" || type == "image" || type == "video_url" || type == "input_video" ||
           type == "video";
}

void text_part(Builder& j, std::string_view text) { j.begin_object().member("type", "text").member("text", text).end_object(); }

void image_part(Builder& j, std::string_view url) {
    j.begin_object().member("type", "image_url").key("image_url").begin_object().member("url", url).end_object().end_object();
}

// A list of blocks, where a single block may stand for a list of one.
std::span<const Value> blocks_of(const Value& v) { return v.is_object() ? std::span<const Value>(&v, 1) : v.items(); }

constexpr std::string_view kBase64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
constexpr std::string_view kEncryptedPrefix = "nibbler.r1:";

}  // namespace

std::string pin_billing_header(std::string_view system) {
    constexpr std::string_view kHeader = "x-anthropic-billing-header:";
    // The header is short: a field beyond this is part of the prompt itself.
    constexpr size_t kReach = 160;
    std::string s(system);
    if (!system.starts_with(kHeader)) return s;
    const auto pin = [&s](size_t from, size_t to) {
        std::fill(s.begin() + static_cast<std::ptrdiff_t>(from), s.begin() + static_cast<std::ptrdiff_t>(to), 'f');
    };
    // cch=<a checksum of the request>;
    if (const size_t field = system.find("cch=", kHeader.size()); field <= kReach) {
        const size_t from = field + 4, to = system.find(';', from);
        if (to != system.npos && to > from && to - from <= 16) pin(from, to);
    }
    // cc_version=<major>.<minor>.<patch>.<varies>;
    if (const size_t field = system.find("cc_version="); field <= kReach) {
        const size_t from = field + 11, to = system.find(';', field);
        if (to != system.npos && from < to && to - from <= 64) {
            int dots = 0;
            for (size_t i = from; i < to; ++i)
                if (system[i] == '.' && ++dots == 3) {
                    pin(i + 1, to);
                    break;
                }
        }
    }
    return s;
}

std::string encrypt_reasoning(std::string_view text) {
    std::string payload;
    Builder(payload).begin_object().member("text", text).end_object();
    const auto byte = [&](size_t i) { return static_cast<uint32_t>(static_cast<uint8_t>(payload[i])); };
    std::string out(kEncryptedPrefix);
    out.reserve(out.size() + (payload.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < payload.size(); i += 3) {
        const uint32_t n = byte(i) << 16 | byte(i + 1) << 8 | byte(i + 2);
        for (int shift = 18; shift >= 0; shift -= 6) out += kBase64[n >> shift & 63];
    }
    if (const size_t rest = payload.size() - i; rest > 0) {
        const uint32_t n = byte(i) << 16 | (rest == 2 ? byte(i + 1) << 8 : 0);
        out += kBase64[n >> 18 & 63];
        out += kBase64[n >> 12 & 63];
        out += rest == 2 ? kBase64[n >> 6 & 63] : '=';
        out += '=';
    }
    return out;
}

bool decrypt_reasoning(std::string_view value, std::string& text) {
    if (!value.starts_with(kEncryptedPrefix)) return false;
    value.remove_prefix(kEncryptedPrefix.size());
    if (value.size() % 4 != 0) return false;
    std::string payload;
    uint32_t n = 0;
    int bits = 0;
    for (size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '=') {
            if (i + 2 < value.size()) return false;
            continue;
        }
        const size_t digit = kBase64.find(value[i]);
        if (digit == kBase64.npos) return false;
        n = n << 6 | static_cast<uint32_t>(digit);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            payload += static_cast<char>(n >> bits & 0xFF);
        }
    }
    json::Document doc;
    if (!doc.parse(payload) || !doc.root()["text"].is_string()) return false;
    text = doc.root()["text"].as_string();
    return true;
}

// ---- Anthropic Messages --------------------------------------------------------------------------------------------

namespace {

constexpr std::string_view kNoDocuments = "documents are not served: this server reads text only";
constexpr std::string_view kToolShape = R"({"name": ..., "input_schema": {...}})";

bool is_text_block(const Value& block) {
    const std::string_view type = block["type"].as_string();
    return block["type"].is_null() || type == "text" || type == "input_text";
}

// An image block as an image_url part: base64 bytes become a data: URL, a url source its URL. Other shapes of pictures
// and videos go over as they are, for the code that reads media.
bool messages_media(Builder& j, const Value& block, Refusal& r) {
    const Value& source = block["source"];
    if (block["type"].as_string() != "image" || !source.is_object()) {
        j.value(block);
        return true;
    }
    const std::string_view kind = source["type"].as_string();
    if (kind == "base64") {
        const Value& type = source["media_type"];
        if (!source["data"].is_string()) return refuse(r, "image source: data must be a base64 string");
        if (!type.is_null() && !type.is_string()) return refuse(r, "image source: media_type must be a string");
        std::string url = "data:";
        url += type.as_string();
        url += ";base64,";
        url += source["data"].as_string();
        image_part(j, url);
        return true;
    }
    if (kind == "url") {
        if (!source["url"].is_string()) return refuse(r, "image source: url must be a string");
        image_part(j, source["url"].as_string());
        return true;
    }
    if (kind == "file")
        return refuse(r, "image source type 'file' needs the Files API, and this server keeps no files: send the image as "
                         "a base64 source");
    return refuse(r, "image source type must be base64 or url, not " + brief(source["type"], 120));
}

bool messages_text(Builder& j, const Value& block, Refusal& r) {
    const Value& text = block["text"];
    if (!text.is_null() && !text.is_string()) return refuse(r, "content text must be a string");
    text_part(j, text.as_string());
    return true;
}

// The content of a system prompt or a tool result: a string, a list of blocks or one block.
bool messages_content(Builder& j, const Value& content, Refusal& r) {
    if (content.is_string() || content.is_null()) {
        j.string(content.as_string());
        return true;
    }
    if (!content.is_object() && !content.is_array()) return refuse(r, "content must be a string, list, or object");
    j.begin_array();
    for (const Value& block : blocks_of(content)) {
        if (!block.is_object()) continue;
        const std::string_view type = block["type"].as_string();
        if (is_text_block(block)) {
            if (!messages_text(j, block, r)) return false;
        } else if (is_media(type)) {
            if (!messages_media(j, block, r)) return false;
        } else if (type == "document") {
            return refuse(r, std::string(kNoDocuments));
        }
    }
    j.end_array();
    return true;
}

bool messages_system(Builder& j, const Value& system, Refusal& r) {
    if (system.is_null() || ((system.is_string() || system.is_array()) && !truthy(system))) return true;
    j.begin_object().member("role", "system").key("content");
    // The billing header is pinned in a system prompt of one text.
    std::string joined(system.as_string());
    size_t texts = system.is_string();
    for (const Value& block : blocks_of(system)) {
        if (!block.is_object() || !is_text_block(block)) continue;
        joined += block["text"].as_string();
        ++texts;
    }
    if (texts == 1 && joined.starts_with("x-anthropic-billing-header:")) j.string(pin_billing_header(joined));
    else if (!messages_content(j, system, r)) return false;
    j.end_object();
    return true;
}

// One message. Its tool results become messages of their own, in front of what else it says.
bool messages_message(Builder& j, const Value& message, Refusal& r) {
    if (!message.is_object()) return refuse(r, "messages must be a list of objects");
    const Value& role = message["role"];
    if (!role.is_string() || role.as_string().empty()) return refuse(r, "each message must have a string role");
    const Value& content = message["content"];
    if (content.is_string()) {
        j.begin_object().member("role", role.as_string()).member("content", content.as_string()).end_object();
        return true;
    }
    if (!content.is_null() && !content.is_object() && !content.is_array())
        return refuse(r, "message content must be a string, list, or object");

    std::string thinking;
    bool thought = false;
    std::vector<const Value*> parts, calls;
    for (const Value& block : blocks_of(content)) {
        if (!block.is_object()) return refuse(r, "message content blocks must be objects");
        const std::string_view type = block["type"].as_string();
        if (is_text_block(block) || is_media(type)) {
            parts.push_back(&block);
        } else if (type == "document") {
            return refuse(r, std::string(kNoDocuments));
        } else if (type == "thinking") {
            const Value& text = block["thinking"];
            if (!text.is_null() && !text.is_string()) return refuse(r, "thinking block must have a string thinking field");
            thinking += text.as_string();
            thought = true;
        } else if (type == "tool_use") {
            calls.push_back(&block);
        } else if (type == "tool_result") {
            j.begin_object().member("role", "tool");
            if (block["tool_use_id"].is_string()) j.member("tool_call_id", block["tool_use_id"].as_string());
            j.key("content");
            if (!messages_content(j, block["content"], r)) return false;
            j.end_object();
        }
        // redacted_thinking, the blocks of Anthropic's own tools and the like have nothing the model can read
    }
    if (parts.empty() && calls.empty() && !thought) return true;

    j.begin_object().member("role", role.as_string()).key("content");
    if (parts.empty()) {
        j.string("");
    } else {
        j.begin_array();
        for (const Value* part : parts)
            if (!(is_media((*part)["type"].as_string()) ? messages_media(j, *part, r) : messages_text(j, *part, r))) return false;
        j.end_array();
    }
    if (thought) j.member("reasoning_content", thinking);
    if (!calls.empty()) {
        j.key("tool_calls").begin_array();
        for (const Value* call : calls) {
            j.begin_object();
            if ((*call)["id"].is_string()) j.member("id", (*call)["id"].as_string());
            j.member("type", "function").key("function").begin_object().key("name").value((*call)["name"]).key("arguments");
            const Value& input = (*call)["input"];
            if (input.is_null()) j.raw("{}");
            else j.value(input);
            j.end_object().end_object();
        }
        j.end_array();
    }
    j.end_object();
    return true;
}

bool messages_tools(Builder& j, const Value& tools, Refusal& r) {
    if (tools.is_null() || (tools.is_array() && tools.size() == 0)) return true;
    const std::string shape = "tools must be a list of tool objects, each " + std::string(kToolShape);
    if (!tools.is_array()) return refuse(r, shape);
    j.key("tools").begin_array();
    for (size_t i = 0; i < tools.size(); ++i) {
        const Value& tool = tools[i];
        const std::string field = at("tools", i);
        if (!tool.is_object()) return refuse(r, shape);
        const std::string_view name = tool["name"].as_string();
        if (name.empty()) return refuse(r, field + " has no name: each tool must be " + std::string(kToolShape));
        const Value& schema = tool["input_schema"];
        if (!schema.is_null() && !schema.is_object())
            return refuse(r, field + " (" + std::string(name) +
                                 R"(): "input_schema" must be an object (the JSON schema of its parameters), not )" +
                                 std::string(type_name(schema)));
        const Value& strict = tool["strict"];
        if (!strict.is_null() && !strict.is_bool()) return refuse(r, field + ".strict must be a boolean", field + ".strict");
        j.begin_object().member("type", "function").key("function").begin_object().member("name", name);
        j.member("description", tool["description"].as_string()).key("parameters");
        if (schema.is_object()) j.value(schema);
        else j.raw("{}");
        if (strict.as_bool()) j.member("strict", true);
        j.end_object().end_object();
    }
    j.end_array();
    return true;
}

// `thinking` and `output_config.effort` as a reasoning effort. A request that says nothing gets the model's own default.
// An effort made out of a budget is marked: a model whose efforts do not follow a length can take another.
void messages_effort(Builder& j, const Value& thinking, const Value& effort) {
    const Value& budget = thinking["budget_tokens"];
    if (thinking["type"].as_string() == "disabled") {
        j.member("reasoning_effort", "none");
    } else if (!effort.is_null() && !(effort.is_string() && effort.as_string().empty()) &&
               !(effort.is_bool() && !effort.as_bool())) {
        j.key("reasoning_effort").value(effort);
    } else if (budget.is_number() && budget.as_double() != 0) {
        const double n = budget.as_double();
        j.member("reasoning_effort", n <= 2048 ? "low" : n <= 8192 ? "medium" : "high").member("effort_from_budget", true);
    }
}

// `tool_choice` in the form of chat completions. What is no known form stays as it is: whoever reads it refuses it.
void chat_tool_choice(Builder& j, const Value& choice) {
    const std::string_view kind = choice["type"].as_string();
    j.key("tool_choice");
    if (kind == "auto" || kind == "none") {
        j.string(kind);
    } else if (kind == "any" || kind == "required") {
        j.string("required");
    } else if (std::string name(choice["name"].as_string());
               !name.empty() && (kind == "tool" || kind == "function" || kind == "custom")) {
        if (const std::string_view space = choice["namespace"].as_string(); !space.empty()) name = std::format("{}.{}", space, name);
        j.begin_object().member("type", "function").key("function").begin_object().member("name", name).end_object().end_object();
    } else {
        j.value(choice);
    }
}

bool messages_request(Builder& j, const Value& request, Refusal& r) {
    const Value* choice = request.find("tool_choice");
    bool one_call = false;
    if (const Value& one = choice ? (*choice)["disable_parallel_tool_use"] : Value(); !one.is_null()) {
        if (!one.is_bool()) return refuse(r, "tool_choice.disable_parallel_tool_use: expected a boolean, not " + brief(one, 80));
        one_call = one.as_bool();
    }
    j.begin_object();
    shared_fields(j, request, one_call ? "parallel_tool_calls" : "");
    j.key("messages").begin_array();
    if (!messages_system(j, request["system"], r)) return false;
    const Value& messages = request["messages"];
    if (!messages.is_null() && !messages.is_array()) return refuse(r, "messages must be a list of objects");
    for (const Value& message : messages.items())
        if (!messages_message(j, message, r)) return false;
    j.end_array();

    if (!messages_tools(j, request["tools"], r)) return false;
    if (choice) chat_tool_choice(j, *choice);
    if (one_call) j.member("parallel_tool_calls", false);

    // `output_config.format`, or the older name `output_format`; the flat {"type": "json_schema", "schema": {...}}.
    const Value& config = request["output_config"];
    if (const Value& format = config["format"]; !format.is_null()) j.key("response_format").value(format);
    else if (const Value& old = request["output_format"]; !old.is_null()) j.key("response_format").value(old);

    const Value& thinking = request["thinking"];
    messages_effort(j, thinking, config["effort"]);
    if (const Value* n = request.find("max_tokens")) j.key("max_tokens").value(*n);
    if (const Value& stops = request["stop_sequences"]; !stops.is_null()) {
        const auto items = stops.items();
        if (!stops.is_array() || !std::all_of(items.begin(), items.end(), [](const Value& s) { return s.is_string(); }))
            return refuse(r, "stop_sequences must be a list of strings");
        j.key("stop_sequences").value(stops);
    }
    // The budget itself limits the thinking as well.
    if (thinking.find("budget_tokens")) j.key("thinking").value(thinking);
    j.end_object();
    return true;
}

}  // namespace

std::expected<std::string, Refusal> messages_to_chat(const Value& request) {
    std::string out;
    Refusal refusal;
    Builder j(out);
    if (!messages_request(j, request, refusal)) return std::unexpected(std::move(refusal));
    return out;
}

// ---- OpenAI Responses ----------------------------------------------------------------------------------------------

namespace {

constexpr const char* kUnsupported = "unsupported_parameter";

bool responses_image(Builder& j, const Value& part, const std::string& field, Refusal& r) {
    const Value& url = part["image_url"];
    if (!url.as_string().empty()) {
        image_part(j, url.as_string());
        return true;
    }
    if (url.is_object()) {
        j.value(part);
        return true;
    }
    if (truthy(part["file_id"]))
        return refuse(r, "input_image with a file_id needs stored files, and this server keeps none: send image_url with a "
                         "data: URL", field + ".file_id", kUnsupported);
    return refuse(r, "input_image needs image_url, a data: URL (data:image/png;base64,...)", field + ".image_url");
}

// The content of a message or a tool's output: a string or a list of parts.
bool responses_content(Builder& j, const Value& content, const std::string& field, Refusal& r) {
    if (content.is_null() || content.is_string()) {
        j.string(content.as_string());
        return true;
    }
    if (!content.is_array()) return refuse(r, "expected a string or an array of content parts", field);
    j.begin_array();
    for (size_t i = 0; i < content.size(); ++i) {
        const Value& part = content[i];
        const std::string here = at(field, i);
        if (part.is_string()) {
            text_part(j, part.as_string());
            continue;
        }
        if (!part.is_object()) return refuse(r, "expected a content part object", here);
        const std::string_view type = part["type"].as_string();
        if (type == "input_text" || type == "output_text" || type == "text" || type == "summary_text" ||
            type == "reasoning_text") {
            const Value& text = part["text"];
            if (!text.is_null() && !text.is_string()) return refuse(r, "text must be a string", here + ".text");
            text_part(j, text.as_string());
        } else if (type == "refusal") {
            const Value& text = part["refusal"];
            if (!text.is_null() && !text.is_string()) return refuse(r, "refusal must be a string", here + ".refusal");
            text_part(j, text.as_string());
        } else if (type == "input_image") {
            if (!responses_image(j, part, here, r)) return false;
        } else if (is_media(type)) {
            j.value(part);   // other shapes of pictures and videos go over as they are, for the code that reads media
        } else if (type == "input_file") {
            return refuse(r, "files are not served: this server reads text only", here, kUnsupported);
        } else {
            return refuse(r, "content parts of type '" + std::string(type) + "' are not supported (text is)", here + ".type",
                          kUnsupported);
        }
    }
    j.end_array();
    return true;
}

// A chat message while the items that make it up are still coming in.
struct Message {
    std::string role;
    std::string content = "\"\"";        // JSON text
    bool plain = false;                  // a system message whose content is one string, `text`
    std::string text;
    std::string thinking;
    bool thought = false;
    std::vector<std::string> calls;      // JSON text of each
    std::vector<std::string> call_ids;
    bool has_call_id = false;            // a tool message that says which call it answers
    std::string call_id;
};

// The input items of a Responses request as chat messages. A model's turn comes as several items (its thinking, its
// text, each of its calls); they become one message again.
class Conversation {
public:
    explicit Conversation(Refusal& refusal) : r_(refusal) {}

    bool add_instructions(const Value& instructions) {
        if (instructions.is_null() || (instructions.is_string() && instructions.as_string().empty())) return true;
        return add_message("system", instructions, "instructions");
    }

    bool add_input(const Value& input) {
        if (input.is_null())
            return refuse(r_, "input is required: a string or an array of input items", "input", "missing_required_parameter");
        if (input.is_string()) return add_message("user", input, "input");
        if (!input.is_array()) return refuse(r_, "input must be a string or an array of input items", "input");
        for (size_t i = 0; i < input.size(); ++i)
            if (!add_item(input[i], at("input", i))) return false;
        return true;
    }

    // Puts tool results into the order of their calls and joins the leading system messages.
    void arrange() {
        order_results();
        // One system message in front, whether the client sent `instructions`, a system item or both: the cached
        // beginning stays the same.
        size_t lead = 0;
        while (lead < messages_.size() && messages_[lead].plain) ++lead;
        if (lead < 2) return;
        std::string joined;
        for (size_t i = 0; i < lead; ++i) joined += (i ? "\n\n" : "") + messages_[i].text;
        messages_.front().content.clear();
        Builder(messages_.front().content).string(joined);
        messages_.erase(messages_.begin() + 1, messages_.begin() + static_cast<std::ptrdiff_t>(lead));
    }

    void write(Builder& j) const {
        j.begin_array();
        for (const Message& m : messages_) {
            j.begin_object().member("role", m.role).key("content").raw(m.content);
            if (m.has_call_id) j.member("tool_call_id", m.call_id);
            if (m.thought) j.member("reasoning_content", m.thinking);
            if (!m.calls.empty()) {
                j.key("tool_calls").begin_array();
                for (const std::string& call : m.calls) j.raw(call);
                j.end_array();
            }
            j.end_object();
        }
        j.end_array();
    }

private:
    bool add_item(const Value& item, const std::string& field) {
        if (!item.is_object()) return refuse(r_, "expected an input item object", field);
        std::string_view kind = item["type"].as_string();
        if (item["type"].is_null() && item.find("role")) kind = "message";
        if (kind == "message") {
            std::string_view role = item["role"].as_string();
            if (role == "developer") role = "system";
            if (role != "user" && role != "assistant" && role != "system")
                return refuse(r_, "unknown message role " + brief(item["role"], 120), field + ".role");
            return add_message(role, item["content"], field + ".content");
        }
        if (kind == "reasoning") return add_reasoning(item, field);
        if (kind == "function_call" || kind == "custom_tool_call") return add_call(item, field, kind == "custom_tool_call");
        if (kind == "function_call_output" || kind == "custom_tool_call_output") return add_result(item, field);
        if (kind == "item_reference")
            return refuse(r_, "item references need stored responses, and this server keeps none: send the items themselves",
                          field, kUnsupported);
        return refuse(r_, "input items of type " + brief(item["type"], 120) + " are not supported", field + ".type",
                      kUnsupported);
    }

    bool add_message(std::string_view role, const Value& content, const std::string& field) {
        std::string text;
        Builder j(text);
        if (!responses_content(j, content, field, r_)) return false;
        if (role == "assistant") {
            begin_turn(std::move(text));
            return true;
        }
        Message m;
        m.role = role;
        m.content = std::move(text);
        m.plain = role == "system" && !content.is_array();
        m.text = content.as_string();
        end_turn(std::move(m));
        return true;
    }

    // A message of the model; the thinking that came before it is its own.
    void begin_turn(std::string content) {
        Message m;
        m.role = "assistant";
        m.content = std::move(content);
        m.thinking = std::exchange(thinking_, {});
        m.thought = std::exchange(thought_, false);
        messages_.push_back(std::move(m));
        turn_open_ = true;
    }
    // A message of somebody else: thinking without a turn of the model's behind it is dropped.
    void end_turn(Message m) {
        messages_.push_back(std::move(m));
        turn_open_ = false;
        thinking_.clear();
        thought_ = false;
    }

    bool add_reasoning(const Value& item, const std::string& field) {
        const Value& content = item["content"];
        if (!content.is_null() && !content.is_array())
            return refuse(r_, "reasoning content must be an array", field + ".content");
        std::string text;
        bool any = false;
        for (size_t i = 0; i < content.size(); ++i) {
            const Value& part = content[i];
            const std::string_view type = part["type"].as_string();
            if (type != "reasoning_text" && type != "text") continue;
            if (!part["text"].is_null() && !part["text"].is_string())
                return refuse(r_, "reasoning text must be a string", at(field + ".content", i) + ".text");
            text += part["text"].as_string();
            any = true;
        }
        // Without plain text the thinking may be in encrypted_content. What another server wrote there is ignored.
        if (const std::string_view sealed = item["encrypted_content"].as_string();
            !any && sealed.starts_with(kEncryptedPrefix) && !decrypt_reasoning(sealed, text))
            return refuse(r_, "this reasoning item's encrypted_content is damaged", field + ".encrypted_content",
                          "invalid_encrypted_content");
        if (text.empty()) return true;
        // Thinking after a text or a call begins the model's next turn.
        if (turn_open_ && (!messages_.back().calls.empty() || messages_.back().content != "\"\"")) turn_open_ = false;
        thinking_ += text;
        thought_ = true;
        return true;
    }

    bool add_call(const Value& item, const std::string& field, bool custom) {
        const std::string_view name = item["name"].as_string();
        if (name.empty()) return refuse(r_, "a function_call needs a name", field + ".name");
        const Value& space = item["namespace"];
        if (!space.is_null() && !space.is_string()) return refuse(r_, "namespace must be a string", field + ".namespace");
        std::string flat(space.as_string());
        if (!flat.empty()) flat += '.';
        flat += name;
        const Value& id = item["call_id"];
        if (!id.is_null() && !id.is_string()) return refuse(r_, "call_id must be a string", field + ".call_id");

        std::string call;
        Builder j(call);
        j.begin_object();
        if (id.is_string()) j.member("id", id.as_string());
        j.member("type", "function").key("function").begin_object().member("name", flat).key("arguments");
        if (custom) j.begin_object().member("input", item["input"].as_string()).end_object();
        else if (!add_arguments(j, item["arguments"], field)) return false;
        j.end_object().end_object();

        if (!turn_open_ || thought_) begin_turn("\"\"");
        messages_.back().calls.push_back(std::move(call));
        messages_.back().call_ids.emplace_back(id.as_string());
        return true;
    }

    // A call's arguments are an object. A text that is none becomes the one argument "arguments".
    bool add_arguments(Builder& j, const Value& given, const std::string& field) {
        const std::string_view text = given.as_string();
        if (given.is_object()) {
            j.value(given);
        } else if (given.is_null() || (given.is_string() && text.find_first_not_of(" \t\r\n") == text.npos)) {
            j.raw("{}");
        } else if (!given.is_string()) {
            return refuse(r_, "function_call arguments must be a JSON string", field + ".arguments");
        } else if (json::Document doc; !doc.parse(text)) {
            j.begin_object().member("arguments", text).end_object();
        } else if (doc.root().is_object()) {
            j.value(doc.root());
        } else {
            j.begin_object().key("arguments").value(doc.root()).end_object();
        }
        return true;
    }

    bool add_result(const Value& item, const std::string& field) {
        const Value& id = item["call_id"];
        if (!id.is_null() && !id.is_string()) return refuse(r_, "call_id must be a string", field + ".call_id");
        Message m;
        m.role = "tool";
        m.has_call_id = id.is_string();
        m.call_id = id.as_string();
        m.content.clear();
        Builder j(m.content);
        const Value& output = item["output"];
        const std::string_view type = output["type"].as_string();
        if (output.is_object() && !is_media(type) && type != "input_file") {
            // An object the client did not turn into a text: the model reads it as JSON, spaced as it learned it.
            std::string text;
            json::dump(output, text, {.ensure_ascii = false});
            j.string(text);
        } else {
            const Value one[1] = {output};
            if (!responses_content(j, output.is_object() ? Value::array(one) : output, field + ".output", r_)) return false;
        }
        end_turn(std::move(m));
        return true;
    }

    // Each run of tool results in the order of the calls right before it, results of unknown calls last.
    void order_results() {
        for (size_t i = 0; i < messages_.size(); ++i) {
            if (messages_[i].role != "tool") continue;
            size_t end = i;
            while (end < messages_.size() && messages_[end].role == "tool") ++end;
            if (i > 0) {
                const std::vector<std::string>& ids = messages_[i - 1].call_ids;
                const auto place = [&](const Message& m) {
                    return m.call_id.empty() ? ids.end() : std::find(ids.begin(), ids.end(), m.call_id);
                };
                std::stable_sort(messages_.begin() + static_cast<std::ptrdiff_t>(i),
                                 messages_.begin() + static_cast<std::ptrdiff_t>(end),
                                 [&](const Message& a, const Message& b) { return place(a) < place(b); });
            }
            i = end;
        }
    }

    Refusal& r_;
    std::vector<Message> messages_;
    bool turn_open_ = false;      // the last message is the model's, and a call may join it
    std::string thinking_;        // thinking that waits for its turn
    bool thought_ = false;
};

// The tools of a Responses request. OpenAI's own (web_search, file_search, ...) cannot run here and are left out.
class ToolList {
public:
    ToolList(ResponsesInfo& info, Refusal& refusal) : j_(text_), info_(info), r_(refusal) {}

    bool add_all(const Value& tools) {
        if (!tools.is_null() && !tools.is_array()) return refuse(r_, "tools must be an array", "tools");
        j_.begin_array();
        for (size_t i = 0; i < tools.size(); ++i)
            if (!add_entry(tools[i], at("tools", i))) return false;
        j_.end_array();
        return true;
    }
    const std::string& text() const { return text_; }

private:
    bool add_entry(const Value& tool, const std::string& field) {
        if (!tool.is_object()) return refuse(r_, "expected a tool object", field);
        const Value& type = tool["type"];
        const std::string_view kind = type.as_string();
        if (!type.is_string()) return refuse(r_, "a tool needs a type", field + ".type");
        if (kind == "function" || kind == "custom") return add_tool(tool, field, {}, {}, kind == "custom");
        if (kind != "namespace") return true;

        const std::string_view name = tool["name"].as_string();
        const Value& description = tool["description"];
        const Value& members = tool["tools"];
        if (name.empty()) return refuse(r_, "a namespace needs a name", field + ".name");
        if (!description.is_null() && !description.is_string())
            return refuse(r_, "namespace description must be a string", field + ".description");
        if (!members.is_null() && !members.is_array()) return refuse(r_, "namespace tools must be an array", field + ".tools");
        for (size_t i = 0; i < members.size(); ++i) {
            const Value& member = members[i];
            const std::string here = at(field + ".tools", i);
            const std::string_view what = member["type"].is_null() ? "function" : member["type"].as_string();
            if (!member.is_object() || (what != "function" && what != "custom"))
                return refuse(r_, "a namespace holds function tools", here);
            if (!add_tool(member, here, name, description.as_string(), what == "custom")) return false;
        }
        return true;
    }

    bool add_tool(const Value& tool, const std::string& field, std::string_view space, std::string_view space_description,
                  bool custom) {
        const std::string name(tool["name"].as_string());
        if (name.empty()) return refuse(r_, "a tool needs a name", field + ".name");
        const Value& own = tool["description"];
        if (!own.is_null() && !own.is_string())
            return refuse(r_, "tool description must be a string", field + ".description");
        std::string description(space_description);
        if (!description.empty() && !own.as_string().empty()) description += "\n\n";
        description += own.as_string();

        const Value& schema = tool["parameters"];
        const Value& strict = tool["strict"];
        const Value& format = tool["format"];
        if (!custom && !schema.is_null() && !schema.is_object())
            return refuse(r_, "tool \"" + name + "\": \"parameters\" must be an object (its JSON schema)", field + ".parameters");
        if (!custom && !strict.is_null() && !strict.is_bool())
            return refuse(r_, "tool \"" + name + "\": strict must be a boolean", field + ".strict");
        if (custom && format["type"].as_string() == "grammar" && truthy(format["definition"])) {
            const Value& syntax = format["syntax"];
            if (!format["definition"].is_string() || (!syntax.is_null() && !syntax.is_string()))
                return refuse(r_, "custom tool grammar definition and syntax must be strings", field + ".format");
            description += "\n\nThe input must follow this " + std::string(syntax.as_string()) + " grammar:\n" +
                           std::string(format["definition"].as_string());
        }

        const std::string flat = space.empty() ? name : std::string(space) + "." + name;
        j_.begin_object().member("type", "function").key("function").begin_object();
        j_.member("name", flat).member("description", description).key("parameters");
        if (custom)
            j_.raw(R"({"type":"object","properties":{"input":{"type":"string","description":"the raw input"}},"required":["input"]})");
        else if (schema.size() > 0)
            j_.value(schema);
        else
            j_.raw(R"({"type":"object","properties":{}})");
        // OpenAI treats a function without the field as strict. Here it is not, so that clients which never say it are
        // not held to schemas they did not write for that.
        if (!custom && strict.as_bool()) j_.member("strict", true);
        j_.end_object().end_object();
        info_.tools.push_back({flat, std::string(space), name, custom, field});
        return true;
    }

    std::string text_;
    Builder j_;
    ResponsesInfo& info_;
    Refusal& r_;
};

// What needs a server that remembers, and values no later check would name rightly.
bool responses_limits(const Value& request, Refusal& r) {
    if (truthy(request["previous_response_id"]))
        return refuse(r, "this server keeps no responses (stateless): send the whole conversation in input instead of "
                         "previous_response_id", "previous_response_id", kUnsupported);
    if (truthy(request["conversation"]))
        return refuse(r, "this server keeps no conversations (stateless): send the whole conversation in input", "conversation",
                      kUnsupported);
    if (truthy(request["background"]))
        return refuse(r, "background responses are not supported: use stream or wait for the answer", "background", kUnsupported);
    if (truthy(request["prompt"]))
        return refuse(r, "stored prompt templates are not supported: send instructions and input", "prompt", kUnsupported);
    if (const Value& n = request["max_output_tokens"]; !n.is_null() && (!n.is_int64() || n.as_int64() < 1))
        return refuse(r, "max_output_tokens must be a positive whole number", "max_output_tokens");
    if (const Value& v = request["reasoning"]; !v.is_null() && !v.is_object())
        return refuse(r, "reasoning must be an object", "reasoning");
    if (const Value& n = request["top_logprobs"]; !n.is_null() && (!n.is_int64() || n.as_int64() < 0 || n.as_int64() > 20))
        return refuse(r, "top_logprobs must be a whole number from 0 to 20", "top_logprobs");
    return true;
}

// `text.format`, the flat {"type": "json_schema", "name", "schema", "strict"}, as `response_format`.
bool responses_format(Builder& j, const Value& text, Refusal& r) {
    if (!text.is_null() && !text.is_object()) return refuse(r, "text must be an object", "text");
    const Value& format = text["format"];
    if (format.is_null()) return true;
    if (!format.is_object()) return refuse(r, "text.format must be an object", "text.format");
    const std::string_view kind = format["type"].as_string();
    if (format["type"].is_null() || kind == "text") return true;
    if (kind != "json_object" && kind != "json_schema")
        return refuse(r, "text.format.type must be text, json_object or json_schema", "text.format.type");
    j.key("response_format").value(format);
    return true;
}

bool responses_request(Builder& j, const Value& request, ResponsesInfo& info, Refusal& r) {
    if (!responses_limits(request, r)) return false;
    for (const Value& wanted : request["include"].items())
        if (wanted.as_string() == "reasoning.encrypted_content") info.encrypted = true;

    Conversation conversation(r);
    if (!conversation.add_instructions(request["instructions"]) || !conversation.add_input(request["input"])) return false;
    conversation.arrange();
    j.begin_object();
    shared_fields(j, request);
    j.key("messages");
    conversation.write(j);

    ToolList tools(info, r);
    if (!tools.add_all(request["tools"])) return false;
    if (!info.tools.empty()) j.key("tools").raw(tools.text());
    if (const Value* choice = request.find("tool_choice")) chat_tool_choice(j, *choice);
    if (const Value& effort = request["reasoning"]["effort"]; !effort.is_null()) j.key("reasoning_effort").value(effort);
    if (const Value& n = request["max_output_tokens"]; !n.is_null()) j.key("max_tokens").value(n);
    if (const Value* stop = request.find("stop")) j.key("stop").value(*stop);
    if (!responses_format(j, request["text"], r)) return false;
    j.end_object();
    return true;
}

}  // namespace

std::expected<std::string, Refusal> responses_to_chat(const Value& request, ResponsesInfo& info) {
    info = {};
    std::string out;
    Refusal refusal;
    Builder j(out);
    if (!responses_request(j, request, info, refusal)) return std::unexpected(std::move(refusal));
    return out;
}

}  // namespace nibbler::dialects
