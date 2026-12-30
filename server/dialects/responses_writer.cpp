// responses_writer.cpp - the answers of OpenAI Responses: the reply as a list of items (reasoning, message,
// function_call, custom_tool_call), streamed as typed events with a running number; the first and the last ones carry
// the whole response object, which is also the body of an answer in one piece.
#include <vector>

#include "server/base/base.h"
#include "server/dialects/values.h"
#include "server/dialects/writers.h"

namespace nibbler::dialects {

namespace {

using json::Builder;

// Clients watch how long ago the last event came, and a comment is none to them.
constexpr double kEventEveryMs = 15'000;

class ResponsesWriter final : public Writer {
public:
    explicit ResponsesWriter(const Form& form)
        : id_("resp_" + random_hex(32)), model_(form.model), created_(static_cast<int64_t>(unix_now())), last_event_(mono_ms()) {
        if (form.responses) info_ = *form.responses;
        const json::Value none;
        const json::Value& request = form.request ? *form.request : none;
        // The fields of the request that the response object repeats, as JSON text.
        const auto echo = [&](std::string_view field, std::string_view otherwise) {
            const json::Value* v = request.find(field);
            return v ? print(*v) : std::string(otherwise);
        };
        const auto echo_set = [&](std::string_view field, std::string_view otherwise) {
            return truthy(request[field]) ? print(request[field]) : std::string(otherwise);
        };
        instructions_ = echo("instructions", "null");
        max_output_tokens_ = echo("max_output_tokens", "null");
        parallel_tool_calls_ = echo("parallel_tool_calls", "true");
        temperature_ = echo("temperature", "null");
        tool_choice_ = echo("tool_choice", "\"auto\"");
        top_p_ = echo("top_p", "null");
        top_logprobs_ = echo("top_logprobs", "null");
        tools_ = echo_set("tools", "[]");
        metadata_ = echo_set("metadata", "{}");
        text_ = request["text"].is_object() ? print(request["text"]) : R"({"format":{"type":"text"}})";
        const json::Value& reasoning = request["reasoning"];
        Builder(reasoning_).begin_object().key("effort").value(reasoning["effort"]).key("summary").value(reasoning["summary"])
            .end_object();
    }

    std::string_view id() const override { return id_; }

    void begin(std::string& out) override {
        response_event(out, "response.created");
        response_event(out, "response.in_progress");
    }

    void text(std::string& out, bool reasoning, std::string_view text) override {
        if (text.empty()) return;
        const Type type = reasoning ? Type::reasoning : Type::message;
        if (!open_ || items_.back().type != type) {
            close(out, "completed");
            open(out, type, {}, {}, {});
        }
        items_.back().text += text;
        event(out, reasoning ? "response.reasoning_text.delta" : "response.output_text.delta", [&](Builder& j) {
            part_place(j);
            j.member("delta", text);
            if (!reasoning) j.key("logprobs").begin_array().end_array();
        });
    }

    void call_start(std::string& out, uint32_t, std::string_view id, std::string_view name) override {
        close(out, "completed");
        // The model knows a tool of a namespace by its joined name; the client gets both parts back.
        const ResponsesTool* tool = nullptr;
        for (const ResponsesTool& t : info_.tools)
            if (t.flat == name) tool = &t;
        if (tool) open(out, tool->custom ? Type::custom : Type::call, id, tool->name, tool->ns);
        else open(out, Type::call, id, name, {});
    }

    void call_args(std::string& out, uint32_t, std::string_view piece) override {
        if (!open_ || items_.back().type != Type::call) return;   // a custom tool's input goes out whole at its end
        items_.back().text += piece;
        event(out, "response.function_call_arguments.delta", [&](Builder& j) {
            item_place(j);
            j.member("delta", piece);
        });
    }

    void call_end(std::string& out, uint32_t, bool complete, std::string_view arguments, std::string_view) override {
        if (!open_ || !complete || !is_call(items_.back().type)) return;
        Item& item = items_.back();
        if (item.type == Type::custom) {
            // The call has the input as its one argument; the client gets the text alone. If the model gave other
            // arguments, it gets those.
            json::Document doc;
            const bool ok = doc.parse(arguments.empty() ? std::string_view("{}") : arguments);
            if (ok && doc.root()["input"].is_string()) item.text = doc.root()["input"].as_string();
            else if (ok && doc.root().is_object()) item.text = print(doc.root());
            else item.text = arguments;
            event(out, "response.custom_tool_call_input.delta", [&](Builder& j) {
                item_place(j);
                j.member("delta", item.text);
            });
        }
        close(out, "completed");
    }

    void keepalive(std::string& out) override {
        if (mono_ms() - last_event_ >= kEventEveryMs) response_event(out, "response.in_progress");
        else out += kKeepalive;
    }

    void finish(std::string& out, const End& end) override {
        const bool length = end.reason == "length";
        const bool half_a_call = open_ && is_call(items_.back().type);
        close(out, length || half_a_call ? "incomplete" : "completed");
        usage_.clear();
        Builder(usage_).begin_object().member("input_tokens", end.prompt_tokens).key("input_tokens_details").begin_object()
            .member("cached_tokens", end.cached_tokens).end_object().member("output_tokens", end.completion_tokens)
            .key("output_tokens_details").begin_object().member("reasoning_tokens", end.reasoning_tokens).end_object()
            .member("total_tokens", end.prompt_tokens + end.completion_tokens).end_object();
        if (length) {
            status_ = "incomplete";
            response_event(out, "response.incomplete");
        } else {
            status_ = "completed";
            completed_at_ = static_cast<int64_t>(unix_now());
            response_event(out, "response.completed");
        }
    }

    void failed(std::string& out, std::string_view message) override {
        if (open_) items_.back().status = "incomplete";
        open_ = false;
        status_ = "failed";
        error_.clear();
        Builder(error_).begin_object().member("code", "server_error").member("message", message).end_object();
        response_event(out, "response.failed");
    }

    std::string body(const End& end) override {
        std::string events;
        finish(events, end);
        std::string s;
        Builder j(s);
        response(j);
        return s;
    }

private:
    enum class Type : uint8_t { reasoning, message, call, custom };
    struct Item {
        Type type = Type::message;
        std::string_view status = "in_progress";
        std::string id;
        std::string text;                // the thinking, the text, a call's arguments or a custom call's input
        std::string call_id, name, ns;   // of a call
        std::string encrypted;           // the thinking once more, for a client that asked for it
        bool part = false;               // a message's one content part has begun
    };
    static bool is_call(Type type) { return type == Type::call || type == Type::custom; }

    static std::string print(const json::Value& v) {
        std::string s;
        Builder(s).value(v);
        return s;
    }

    template <class F>
    void event(std::string& out, std::string_view type, F&& members) {
        typed_event(out, type, [&](Builder& j) {
            j.member("sequence_number", sequence_++);
            members(j);
        });
        last_event_ = mono_ms();
    }
    void response_event(std::string& out, std::string_view type) {
        event(out, type, [&](Builder& j) { response(j.key("response")); });
    }

    // The members that say which item, and which part of it, an event is about: always the newest.
    int64_t index() const { return static_cast<int64_t>(items_.size()) - 1; }
    void item_place(Builder& j) const { j.member("item_id", items_.back().id).member("output_index", index()); }
    void part_place(Builder& j) const {
        item_place(j);
        j.member("content_index", 0);
    }

    static void part(Builder& j, const Item& item) {
        j.begin_object().member("type", "output_text").member("text", item.text).key("annotations").begin_array().end_array();
        j.key("logprobs").begin_array().end_array().end_object();
    }

    static void write(Builder& j, const Item& item) {
        const auto head = [&](std::string_view type) { j.member("type", type).member("status", item.status); };
        const auto call = [&](std::string_view input) {
            j.member("call_id", item.call_id).member("name", item.name).member(input, item.text);
            if (!item.ns.empty()) j.member("namespace", item.ns);
        };
        j.begin_object().member("id", item.id);
        switch (item.type) {
            case Type::reasoning:
                head("reasoning");
                j.key("summary").begin_array().end_array().key("content").begin_array().begin_object();
                j.member("type", "reasoning_text").member("text", item.text).end_object().end_array();
                if (!item.encrypted.empty()) j.member("encrypted_content", item.encrypted);
                break;
            case Type::message:
                head("message");
                j.member("role", "assistant").key("content").begin_array();
                if (item.part) part(j, item);
                j.end_array();
                break;
            case Type::call:
                head("function_call");
                call("arguments");
                break;
            case Type::custom:
                head("custom_tool_call");
                call("input");
                break;
        }
        j.end_object();
    }

    // The response object as it stands.
    void response(Builder& j) const {
        const auto json_or_null = [](const std::string& json) { return json.empty() ? std::string_view("null") : json; };
        j.begin_object().member("id", id_).member("object", "response").member("created_at", created_);
        j.member("status", status_).member("background", false).key("error").raw(json_or_null(error_));
        j.key("incomplete_details").raw(status_ == "incomplete" ? R"({"reason":"max_output_tokens"})" : "null");
        j.key("instructions").raw(instructions_).key("max_output_tokens").raw(max_output_tokens_).member("model", model_);
        j.key("output").begin_array();
        for (const Item& item : items_) write(j, item);
        j.end_array().key("parallel_tool_calls").raw(parallel_tool_calls_).member("previous_response_id", nullptr);
        j.key("reasoning").raw(reasoning_).member("store", false).key("temperature").raw(temperature_);
        j.key("text").raw(text_).key("tool_choice").raw(tool_choice_).key("tools").raw(tools_);
        j.key("top_p").raw(top_p_).key("top_logprobs").raw(top_logprobs_).member("truncation", "disabled");
        j.key("usage").raw(json_or_null(usage_)).member("user", nullptr).key("metadata").raw(metadata_);
        if (completed_at_ > 0) j.member("completed_at", completed_at_);
        j.end_object();
    }

    void open(std::string& out, Type type, std::string_view call_id, std::string_view name, std::string_view ns) {
        Item item;
        item.type = type;
        item.id = (type == Type::reasoning ? "rs_" : type == Type::message ? "msg_" : type == Type::call ? "fc_" : "ctc_") +
                  random_hex(32);
        item.call_id = call_id;
        item.name = name;
        item.ns = ns;
        items_.push_back(std::move(item));
        open_ = true;
        event(out, "response.output_item.added", [&](Builder& j) {
            write(j.member("output_index", index()).key("item"), items_.back());
        });
        if (type != Type::message) return;
        items_.back().part = true;
        event(out, "response.content_part.added", [&](Builder& j) {
            part_place(j);
            part(j.key("part"), items_.back());
        });
    }

    void close(std::string& out, std::string_view status) {
        if (!open_) return;
        open_ = false;
        Item& item = items_.back();
        item.status = status;
        switch (item.type) {
            case Type::message:
                event(out, "response.output_text.done", [&](Builder& j) {
                    part_place(j);
                    j.member("text", item.text).key("logprobs").begin_array().end_array();
                });
                event(out, "response.content_part.done", [&](Builder& j) {
                    part_place(j);
                    part(j.key("part"), item);
                });
                break;
            case Type::reasoning:
                event(out, "response.reasoning_text.done", [&](Builder& j) {
                    part_place(j);
                    j.member("text", item.text);
                });
                if (info_.encrypted) item.encrypted = encrypt_reasoning(item.text);
                break;
            case Type::call:
                event(out, "response.function_call_arguments.done", [&](Builder& j) {
                    item_place(j);
                    j.member("name", item.name).member("arguments", item.text);
                });
                break;
            case Type::custom:
                event(out, "response.custom_tool_call_input.done", [&](Builder& j) {
                    item_place(j);
                    j.member("input", item.text);
                });
                break;
        }
        event(out, "response.output_item.done", [&](Builder& j) {
            write(j.member("output_index", index()).key("item"), item);
        });
    }

    ResponsesInfo info_;
    const std::string id_, model_;
    const int64_t created_;
    int64_t completed_at_ = 0, sequence_ = 0;
    // JSON texts of the response object
    std::string instructions_, max_output_tokens_, parallel_tool_calls_, temperature_, tool_choice_, top_p_, top_logprobs_,
        tools_, metadata_, text_, reasoning_, usage_, error_;
    std::string_view status_ = "in_progress";
    std::vector<Item> items_;
    bool open_ = false;          // more of the newest item may come
    double last_event_;
};

}  // namespace

std::unique_ptr<Writer> make_responses_writer(const Form& form) { return std::make_unique<ResponsesWriter>(form); }

}  // namespace nibbler::dialects
