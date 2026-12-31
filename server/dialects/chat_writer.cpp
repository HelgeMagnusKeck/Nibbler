// chat_writer.cpp - the answers of OpenAI's two older families: chat completions (chat.completion.chunk events, one
// chat.completion body) and text completions (text_completion). Beyond OpenAI's members they carry llama.cpp's
// `timings` and `prompt_progress`, and `reasoning_content` for the thinking.
#include <vector>

#include "sdk/json/builder.h"
#include "sdk/text/utf8.h"
#include "server/base/base.h"
#include "server/dialects/writers.h"

namespace nibbler::dialects {

namespace {

using json::Builder;

// What a piece of a reply is; the probabilities of its tokens are filed by it.
enum class Part : uint8_t { answer, thinking, call };

// Both families: the head of every event, progress, timings, probabilities and the end of a stream.
class CompletionsWriter : public Writer {
public:
    CompletionsWriter(Api api, const Form& form, std::string_view id_prefix, std::string_view event_object)
        : api_(api), stream_(form.stream), usage_apart_(form.include_usage), progress_(form.return_progress && form.stream),
          piece_timings_(form.timings_per_token), logprobs_(form.logprobs), id_(std::string(id_prefix) + random_hex(24)),
          model_(form.model), created_(static_cast<int64_t>(unix_now())) {
        // The same in every event of a stream, so it is written once.
        head_ = "data: ";
        Builder(head_).begin_object().member("id", id_).member("object", event_object).member("created", created_)
            .member("model", model_).key("choices").begin_array();
    }

    std::string_view id() const override { return id_; }

    void progress(std::string& out, const Progress& p) override {
        if (!progress_) return;
        last_ = p;
        progress_event(out);
    }
    void prompt_read(std::string& out) override {
        // The last report may come from before the end. A client that shows it should see the whole prompt read.
        if (!progress_sent_ || last_.processed >= last_.total) return;
        last_.processed = last_.total;
        progress_event(out);
    }

    void timings(const Timings& now) override {
        if (piece_timings_) now_ = now;
    }

    void token(const TokenLogprob& written, std::span<const TokenLogprob> best) override {
        if (!logprobs_) return;
        if (!waiting_.empty()) waiting_ += ',';
        Builder j(waiting_);
        probability(j.begin_object(), written);
        j.key("top_logprobs").begin_array();
        for (const TokenLogprob& t : best) {
            j.begin_object();
            probability(j, t);
            j.end_object();
        }
        j.end_array().end_object();
    }

    void keepalive(std::string& out) override { out += kKeepalive; }

    void failed(std::string& out, std::string_view message) override {
        out += "data: ";
        out += error_body(api_, "server_error", message);
        out += "\n\ndata: [DONE]\n\n";
    }

protected:
    // One event with a piece of the reply: `choice` writes the members in front of finish_reason.
    template <class F>
    void piece(std::string& out, Part part, uint32_t call, F&& choice) {
        const std::string probabilities = take_logprobs(part, call);
        out += head_;
        out += "{\"index\":0,";
        choice();
        out += ",\"finish_reason\":null";
        out += probabilities;
        out += "}]";
        if (now_.written > 0) {
            out += ",\"timings\":";
            out += timings_json(now_);
        }
        out += "}\n\n";
    }

    // Files the probabilities that wait under the part of the reply that now comes. A stream gets them as the member to
    // put beside the piece; for one body they are collected.
    std::string take_logprobs(Part part, uint32_t call) {
        if (!logprobs_) return {};
        last_part_ = part;
        last_call_ = call;
        if (waiting_.empty()) return {};
        std::string s;
        if (stream_) {
            s = ",\"logprobs\":{\"content\":[";
            if (part == Part::answer) s += waiting_ + "]";
            else if (part == Part::thinking) s += "],\"reasoning_content\":[" + waiting_ + "]";
            else s += "],\"tool_calls\":[{\"index\":" + std::to_string(call) + ",\"content\":[" + waiting_ + "]}]";
            s += '}';
        } else {
            if (part == Part::call && call_probabilities_.size() <= call) call_probabilities_.resize(call + 1);
            std::string& list = part == Part::answer     ? answer_probabilities_
                                : part == Part::thinking ? thinking_probabilities_
                                                         : call_probabilities_[call];
            if (!list.empty()) list += ',';
            list += waiting_;
        }
        waiting_.clear();
        return s;
    }
    // Those of tokens that brought no text of their own go with the last part.
    std::string last_logprobs() { return take_logprobs(last_part_, last_call_); }

    // The body's `logprobs`.
    void collected_logprobs(Builder& j) const {
        const auto list = [&j](std::string_view entries) { j.raw("[" + std::string(entries) + "]"); };
        j.key("logprobs").begin_object().key("content");
        list(answer_probabilities_);
        if (!thinking_probabilities_.empty()) {
            j.key("reasoning_content");
            list(thinking_probabilities_);
        }
        if (!call_probabilities_.empty()) {
            j.key("tool_calls").begin_array();
            for (size_t i = 0; i < call_probabilities_.size(); ++i) {
                j.begin_object().member("index", static_cast<uint64_t>(i)).key("content");
                list(call_probabilities_[i]);
                j.end_object();
            }
            j.end_array();
        }
        j.end_object();
    }

    const Api api_;
    const bool stream_, usage_apart_, progress_, piece_timings_, logprobs_;
    const std::string id_, model_;
    const int64_t created_;
    std::string head_;

private:
    void progress_event(std::string& out) {
        progress_sent_ = true;
        out += head_;
        out += R"({"index":0,"delta":{"role":"assistant","content":null},"finish_reason":null}],"prompt_progress":)";
        Builder(out).begin_object().member("total", last_.total).member("cache", last_.cached)
            .member("processed", last_.processed).member("time_ms", static_cast<int64_t>(last_.ms)).end_object();
        out += "}\n\n";
    }

    // The token as text, where bytes that are no whole character become U+FFFD, and as the bytes it is.
    static void probability(Builder& j, const TokenLogprob& t) {
        std::string shown;
        text::utf8_sanitize(t.bytes, shown);
        j.member("token", shown).member("logprob", round_to(t.logprob, 6)).key("bytes").begin_array();
        for (const char c : t.bytes) j.integer(static_cast<unsigned char>(c));
        j.end_array();
    }

    Progress last_;
    bool progress_sent_ = false;
    Timings now_;
    // Probabilities as JSON objects joined by commas.
    std::string waiting_, answer_probabilities_, thinking_probabilities_;
    std::vector<std::string> call_probabilities_;   // by call
    Part last_part_ = Part::answer;
    uint32_t last_call_ = 0;
};

class ChatWriter final : public CompletionsWriter {
public:
    explicit ChatWriter(const Form& form) : CompletionsWriter(Api::chat, form, "chatcmpl-", "chat.completion.chunk") {}

    void begin(std::string& out) override {
        out += head_;
        out += R"({"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]})";
        out += "\n\n";
    }

    void text(std::string& out, bool reasoning, std::string_view text) override {
        if (text.empty()) return;
        const Part part = reasoning ? Part::thinking : Part::answer;
        if (!stream_) {
            take_logprobs(part, 0);
            (reasoning ? thinking_ : answer_) += text;
            return;
        }
        piece(out, part, 0, [&] {
            out += reasoning ? "\"delta\":{\"reasoning_content\":\"" : "\"delta\":{\"content\":\"";
            json::append_escaped(out, text);
            out += "\"}";
        });
    }

    void call_start(std::string& out, uint32_t call, std::string_view id, std::string_view name) override {
        if (!stream_) {
            take_logprobs(Part::call, call);
            if (calls_.size() <= call) calls_.resize(call + 1);
            calls_[call].id = id;
            calls_[call].name = name;
            return;
        }
        piece(out, Part::call, call, [&] {
            out += "\"delta\":{\"tool_calls\":[";
            Builder(out).begin_object().member("index", call).member("id", id).member("type", "function").key("function")
                .begin_object().member("name", name).member("arguments", "").end_object().end_object();
            out += "]}";
        });
    }

    void call_args(std::string& out, uint32_t call, std::string_view piece_of_json) override {
        if (!stream_) {
            take_logprobs(Part::call, call);
            return;
        }
        piece(out, Part::call, call, [&] {
            out += "\"delta\":{\"tool_calls\":[{\"index\":" + std::to_string(call) + ",\"function\":{\"arguments\":\"";
            json::append_escaped(out, piece_of_json);
            out += "\"}}]}";
        });
    }

    void call_end(std::string&, uint32_t call, bool complete, std::string_view arguments, std::string_view) override {
        if (stream_ || calls_.size() <= call) return;
        calls_[call].arguments = arguments;
        calls_[call].complete = complete;
    }

    void finish(std::string& out, const End& end) override {
        std::string probabilities = last_logprobs();
        if (logprobs_ && probabilities.empty()) probabilities = R"(,"logprobs":{"content":[]})";
        const std::string usage = usage_json(end);
        out += head_;
        out += "{\"index\":0,\"delta\":{},\"finish_reason\":";
        Builder(out).string(end.reason);
        out += probabilities;
        out += "}],\"usage\":";
        out += usage_apart_ ? "null" : usage;
        if (!end.timings.empty()) {
            out += ",\"timings\":";
            out += end.timings;
        }
        out += "}\n\n";
        if (usage_apart_) {
            out += head_;
            out += "],\"usage\":" + usage + "}\n\n";
        }
        out += "data: [DONE]\n\n";
    }

    std::string body(const End& end) override {
        last_logprobs();
        std::string s;
        Builder j(s);
        j.begin_object().member("id", id_).member("object", "chat.completion").member("created", created_);
        j.member("model", model_).key("choices").begin_array().begin_object().member("index", 0);
        j.key("message").begin_object().member("role", "assistant");
        if (answer_.empty()) j.member("content", nullptr);
        else j.member("content", answer_);
        if (!thinking_.empty()) j.member("reasoning_content", thinking_);
        bool any = false;
        for (const Call& call : calls_) any = any || call.complete;
        if (any) {
            j.key("tool_calls").begin_array();
            for (const Call& call : calls_) {
                if (!call.complete) continue;   // nobody can answer half a call
                j.begin_object().member("id", call.id).member("type", "function").key("function").begin_object();
                j.member("name", call.name).member("arguments", call.arguments).end_object().end_object();
            }
            j.end_array();
        }
        j.end_object().member("finish_reason", end.reason);
        if (logprobs_) collected_logprobs(j);
        j.end_object().end_array().key("usage").raw(usage_json(end));
        if (!end.timings.empty()) j.key("timings").raw(end.timings);
        j.end_object();
        return s;
    }

private:
    struct Call {
        std::string id, name, arguments;
        bool complete = false;
    };
    // For one body only.
    std::string answer_, thinking_;
    std::vector<Call> calls_;
};

class TextWriter final : public CompletionsWriter {
public:
    explicit TextWriter(const Form& form) : CompletionsWriter(Api::completions, form, "cmpl-", "text_completion.chunk") {}

    void begin(std::string&) override {}

    void text(std::string& out, bool, std::string_view text) override {
        if (text.empty()) return;
        if (!stream_) {
            take_logprobs(Part::answer, 0);
            text_ += text;
            return;
        }
        piece(out, Part::answer, 0, [&] {
            out += "\"text\":\"";
            json::append_escaped(out, text);
            out += '"';
        });
    }

    // A text completion has no calls: its reply is the text the model wrote.
    void call_start(std::string&, uint32_t, std::string_view, std::string_view) override {}
    void call_args(std::string&, uint32_t, std::string_view) override {}
    void call_end(std::string&, uint32_t, bool, std::string_view, std::string_view) override {}

    void finish(std::string& out, const End& end) override {
        out += head_;
        out += "{\"index\":0,\"text\":\"\",\"finish_reason\":";
        Builder(out).string(end.reason);
        out += ",\"stop_reason\":null}],\"usage\":" + usage_json(end);
        if (!end.timings.empty()) {
            out += ",\"timings\":";
            out += end.timings;
        }
        out += "}\n\ndata: [DONE]\n\n";
    }

    std::string body(const End& end) override {
        last_logprobs();
        std::string s;
        Builder j(s);
        j.begin_object().member("id", id_).member("object", "text_completion").member("created", created_);
        j.member("model", model_).key("choices").begin_array().begin_object().member("index", 0).member("text", text_);
        j.member("finish_reason", end.reason).member("stop_reason", nullptr);
        if (logprobs_) collected_logprobs(j);
        j.end_object().end_array().key("usage").raw(usage_json(end));
        if (!end.timings.empty()) j.key("timings").raw(end.timings);
        j.end_object();
        return s;
    }

private:
    std::string text_;   // for one body only
};

}  // namespace

std::unique_ptr<Writer> make_chat_writer(const Form& form) { return std::make_unique<ChatWriter>(form); }
std::unique_ptr<Writer> make_completion_writer(const Form& form) { return std::make_unique<TextWriter>(form); }

}  // namespace nibbler::dialects
