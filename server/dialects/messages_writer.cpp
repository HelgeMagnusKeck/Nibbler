// messages_writer.cpp - the answers of Anthropic Messages: the reply as a list of blocks (thinking, text, tool_use),
// streamed as message_start, the blocks one after the other, message_delta and message_stop.
#include <vector>

#include "server/base/base.h"
#include "server/dialects/writers.h"

namespace nibbler::dialects {

namespace {

using json::Builder;

class MessagesWriter final : public Writer {
public:
    explicit MessagesWriter(const Form& form)
        : id_("msg_" + random_hex(24)), model_(form.model), prompt_tokens_(form.prompt_tokens), stream_(form.stream) {}

    std::string_view id() const override { return id_; }

    void begin(std::string& out) override {
        typed_event(out, "message_start", [&](Builder& j) {
            j.key("message").begin_object();
            head(j);
            j.key("content").begin_array().end_array().member("stop_reason", nullptr).member("stop_sequence", nullptr);
            j.key("usage").begin_object().member("input_tokens", prompt_tokens_).member("output_tokens", 0).end_object();
            j.end_object();
        });
    }

    void text(std::string& out, bool reasoning, std::string_view text) override {
        if (text.empty()) return;
        const Kind kind = reasoning ? Kind::thinking : Kind::text;
        if (open_ != kind) open(out, kind, {}, {});
        if (!stream_) {
            blocks_.back().text += text;
            return;
        }
        delta(out, reasoning ? "thinking_delta" : "text_delta", reasoning ? "thinking" : "text", text);
    }

    void call_start(std::string& out, uint32_t, std::string_view id, std::string_view name) override {
        open(out, Kind::tool, id, name);
    }

    void call_args(std::string& out, uint32_t, std::string_view piece) override {
        if (open_ == Kind::tool && stream_) delta(out, "input_json_delta", "partial_json", piece);
    }

    void call_end(std::string&, uint32_t, bool complete, std::string_view arguments, std::string_view raw) override {
        if (open_ != Kind::tool || stream_) return;
        Block& block = blocks_.back();
        block.complete = complete;
        block.text = arguments;
        block.raw = raw;
    }

    void keepalive(std::string& out) override { out += kKeepalive; }

    void finish(std::string& out, const End& end) override {
        close(out);
        typed_event(out, "message_delta", [&](Builder& j) {
            j.key("delta").begin_object();
            stopped(j, end, stop_reason(end));
            j.end_object().key("usage").begin_object();
            j.member("input_tokens", end.prompt_tokens - end.cached_tokens);
            j.member("cache_read_input_tokens", end.cached_tokens).member("output_tokens", end.completion_tokens).end_object();
            if (!end.timings.empty()) j.key("timings").raw(end.timings);
        });
        typed_event(out, "message_stop", [](Builder&) {});
    }

    void failed(std::string& out, std::string_view message) override {
        typed_event(out, "error", [&](Builder& j) {
            j.key("error").begin_object().member("type", "api_error").member("message", message).end_object();
        });
    }

    std::string body(const End& end) override {
        std::string s;
        Builder j(s);
        j.begin_object();
        head(j);
        j.key("content").begin_array();
        bool tool_use = false;
        for (const Block& block : blocks_) {
            if (block.kind == Kind::thinking) {
                j.begin_object().member("type", "thinking").member("thinking", block.text).member("signature", "").end_object();
            } else if (block.kind == Kind::text) {
                text_block(j, block.text);
            } else if (block.complete) {
                // The input of a tool_use block is an object. Arguments that are none go out as the model wrote the
                // call, as text: a client could not read the block.
                json::Document doc;
                if (doc.parse(block.text.empty() ? std::string_view("{}") : block.text) && doc.root().is_object()) {
                    j.begin_object().member("type", "tool_use").member("id", block.id).member("name", block.name);
                    j.key("input").value(doc.root()).end_object();
                    tool_use = true;
                } else {
                    text_block(j, block.raw);
                }
            }   // half a call has no input: it is left out
        }
        j.end_array();
        // tool_use is only said with a tool_use block to answer.
        stopped(j, end, end.reason == "tool_calls" && !tool_use ? "end_turn" : stop_reason(end));
        j.key("usage").begin_object().member("input_tokens", end.prompt_tokens - end.cached_tokens);
        j.member("output_tokens", end.completion_tokens).member("cache_read_input_tokens", end.cached_tokens).end_object();
        if (!end.timings.empty()) j.key("timings").raw(end.timings);
        j.end_object();
        return s;
    }

private:
    enum class Kind : uint8_t { none, thinking, text, tool };
    struct Block {
        Kind kind = Kind::none;
        std::string text;         // the thinking, the text, or a call's arguments as JSON
        std::string id, name;     // of a call
        std::string raw;          // a call as the model wrote it
        bool complete = false;    // of a call
    };

    void head(Builder& j) const {
        j.member("id", id_).member("type", "message").member("role", "assistant").member("model", model_);
    }

    static void text_block(Builder& j, std::string_view text) {
        j.begin_object().member("type", "text").member("text", text).end_object();
    }

    static std::string_view stop_reason(const End& end) {
        return !end.stop.empty() ? "stop_sequence" : end.reason == "tool_calls" ? "tool_use"
               : end.reason == "length" ? "max_tokens" : "end_turn";
    }
    static void stopped(Builder& j, const End& end, std::string_view reason) {
        j.member("stop_reason", reason);
        if (end.stop.empty()) j.member("stop_sequence", nullptr);
        else j.member("stop_sequence", end.stop);
    }

    void delta(std::string& out, std::string_view type, std::string_view field, std::string_view text) {
        typed_event(out, "content_block_delta", [&](Builder& j) {
            j.member("index", index_).key("delta").begin_object().member("type", type).member(field, text).end_object();
        });
    }

    void open(std::string& out, Kind kind, std::string_view id, std::string_view name) {
        close(out);
        ++index_;
        open_ = kind;
        if (!stream_) {
            blocks_.push_back({.kind = kind, .text = {}, .id = std::string(id), .name = std::string(name), .raw = {}});
            return;
        }
        typed_event(out, "content_block_start", [&](Builder& j) {
            j.member("index", index_).key("content_block").begin_object();
            if (kind == Kind::thinking) j.member("type", "thinking").member("thinking", "").member("signature", "");
            else if (kind == Kind::text) j.member("type", "text").member("text", "");
            else j.member("type", "tool_use").member("id", id).member("name", name).key("input").begin_object().end_object();
            j.end_object();
        });
    }
    void close(std::string& out) {
        if (open_ != Kind::none && stream_)
            typed_event(out, "content_block_stop", [&](Builder& j) { j.member("index", index_); });
        open_ = Kind::none;
    }

    const std::string id_, model_;
    const int64_t prompt_tokens_;
    const bool stream_;
    int32_t index_ = -1;             // of the newest block
    Kind open_ = Kind::none;         // what the newest block is, while more of it may come
    std::vector<Block> blocks_;      // for one body only
};

}  // namespace

std::unique_ptr<Writer> make_messages_writer(const Form& form) { return std::make_unique<MessagesWriter>(form); }

}  // namespace nibbler::dialects
