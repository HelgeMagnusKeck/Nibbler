// front.cpp - the fake model's vocabulary, chat format and reply reader (front.h).
#include "front.h"

#include "sdk/json/json.h"
#include "sdk/text/utf8.h"

namespace fake {

using namespace nibbler;

namespace {

// Joined from single bytes, lowest first; every token is two earlier ones put together.
constexpr std::string_view kWords[] = {" t",  "he",  " a",  "in",   "er",  "on",  "re",   " the", "nd",    " and",
                                       "ing", "ou",  " y",  " you", "or",  " f",  " for", "ll",   "Hello", " w",
                                       "orld", " world", "is", " is", "  ", "    ", "\n\n"};
constexpr std::string_view kControls[] = {"<end>", "<system>", "<user>", "<assistant>", "<think>", "</think>"};
static_assert(std::size(kControls) == static_cast<size_t>(Control::count));
constexpr std::string_view kEfforts[] = {"none", "high"};

constexpr std::string_view kThought = "I repeat what you said.";

class FakeParser final : public Parser {
public:
    FakeParser(const FakeFront& front, bool thinking) : front_(front), thinking_(thinking) {}
    bool push(int32_t id, std::vector<Event>& events) override {
        text_.clear();
        if (id == front_.id(Control::end)) {
            flush(events);
            return true;
        }
        if (thinking_ && id == front_.id(Control::end_think)) {
            flush(events);
            thinking_ = false;
            return false;
        }
        // A token may end inside a character: the stream holds such bytes back until the rest arrives.
        stream_.push(front_.token_bytes(id), text_);
        if (!text_.empty()) events.push_back({kind(), text_});
        return false;
    }
    void finish(std::vector<Event>& events) override {
        text_.clear();
        flush(events);
    }
    bool thinking() const override { return thinking_; }

private:
    EventKind kind() const { return thinking_ ? EventKind::reasoning : EventKind::content; }
    void flush(std::vector<Event>& events) {
        stream_.finish(text_);
        if (!text_.empty()) events.push_back({kind(), text_});
    }
    const FakeFront& front_;
    bool thinking_;
    text::Utf8Stream stream_;
    std::string text_;   // what the events of the last call point to
};

// A message's content: a string, or a list of parts of which the text ones count.
std::string content_of(const json::Value& message) {
    const json::Value& c = message["content"];
    if (c.is_string()) return std::string(c.as_string());
    std::string s;
    for (const json::Value& part : c.items()) s += part["text"].as_string();
    return s;
}

}  // namespace

FakeFront::FakeFront(int32_t max_context) {
    offset_.push_back(0);
    const auto add = [&](std::string_view token) {
        bytes_ += token;
        offset_.push_back(static_cast<uint32_t>(bytes_.size()));
    };
    for (int b = 0; b < 256; ++b) {
        const char c = static_cast<char>(b);
        add({&c, 1});
    }
    for (const std::string_view w : kWords) add(w);
    first_control_ = static_cast<int32_t>(offset_.size() - 1);
    for (const std::string_view c : kControls) add(c);
    // The control tokens are no part of the byte-pair table, so text can never turn into one.
    std::string error;
    pairs_.build(bytes_.data(), std::span(offset_).first(static_cast<size_t>(first_control_) + 1), &error);

    end_id_ = id(Control::end);
    encode(" That is enough.", false, wrap_up_);
    wrap_up_.push_back(id(Control::end_think));
    facts_.model_id = "fake";
    facts_.vocab = static_cast<int32_t>(offset_.size() - 1);
    facts_.max_context = max_context;
    facts_.end_ids = {&end_id_, 1};
    facts_.think_open = id(Control::think), facts_.think_close = id(Control::end_think);
    facts_.wrap_up = wrap_up_;
    facts_.efforts = kEfforts;
}

std::string_view FakeFront::token_bytes(int32_t id) const {
    if (id < 0 || id >= facts_.vocab) return {};
    const auto i = static_cast<size_t>(id);
    return std::string_view(bytes_).substr(offset_[i], offset_[i + 1] - offset_[i]);
}

void FakeFront::encode(std::string_view text, bool special, std::vector<int32_t>& ids) const {
    std::string clean;
    if (!text::utf8_valid(text)) {
        text::utf8_sanitize(text, clean);
        text = clean;
    }
    const auto plain = [&](std::string_view s) {
        // A piece is a word with the blank in front of it.
        while (!s.empty()) {
            const size_t next = s.find(' ', 1);
            const std::string_view piece = s.substr(0, next);
            pairs_.encode(reinterpret_cast<const uint8_t*>(piece.data()), piece.size(), ids);
            s.remove_prefix(piece.size());
        }
    };
    while (special && !text.empty()) {
        size_t at = text.npos;
        int32_t found = 0;
        for (int32_t c = first_control_; c < facts_.vocab; ++c)
            if (const size_t p = text.find(token_bytes(c)); p < at) at = p, found = c;
        if (at == text.npos) break;
        plain(text.substr(0, at));
        ids.push_back(found);
        text.remove_prefix(at + token_bytes(found).size());
    }
    plain(text);
}

Result<std::unique_ptr<Prompt>> FakeFront::chat(std::string_view request, const RenderOptions& options) const {
    json::Document doc;
    if (!doc.parse(request)) return fail("the request is not JSON: {}", json::message(doc.error().code));
    const json::Value& messages = doc.root()["messages"];
    if (!messages.is_array() || messages.size() == 0) return fail("'messages' must be a list with at least one message");
    auto p = std::make_unique<FakePrompt>();
    std::string last;
    for (const json::Value& m : messages.items()) {
        const std::string_view role = m["role"].as_string();
        const Control c = role == "user"                            ? Control::user
                          : role == "assistant"                     ? Control::assistant
                          : role == "system" || role == "developer" ? Control::system
                                                                    : Control::count;
        if (c == Control::count) return fail("a message has the unknown role '{}'", role);
        const std::string text = content_of(m);
        p->tokens.push_back(id(c));
        encode(text, false, p->tokens);
        p->tokens.push_back(id(Control::end));
        if (c == Control::user) last = text;
    }
    const std::string_view effort = doc.root()["reasoning_effort"].as_string();
    p->effort = effort.empty() || effort == "none" ? kEfforts[0] : kEfforts[1];
    if (options.open_reply) {
        p->tokens.push_back(id(Control::assistant));
        if (p->effort != kEfforts[0]) {
            p->tokens.push_back(id(Control::think));
            p->thinking = true;
            encode(kThought, false, p->reply);
            p->reply.push_back(id(Control::end_think));
        }
        encode(last, false, p->reply);
    }
    p->reply.push_back(id(Control::end));
    p->ids = p->tokens;
    if (options.want_text) {
        for (const int32_t t : p->tokens) p->kept_text += token_bytes(t);
        p->text = p->kept_text;
    }
    return p;
}

Result<std::unique_ptr<Prompt>> FakeFront::prompt(std::string_view text, bool special) const {
    std::vector<int32_t> ids;
    encode(text, special, ids);
    return prompt(ids);
}

Result<std::unique_ptr<Prompt>> FakeFront::prompt(std::span<const int32_t> ids) const {
    if (ids.empty()) return fail("the prompt is empty");
    for (const int32_t t : ids)
        if (t < 0 || t >= facts_.vocab) return fail("token {} is outside the vocabulary of {}", t, facts_.vocab);
    auto p = std::make_unique<FakePrompt>();
    p->tokens.assign(ids.begin(), ids.end());
    p->reply = p->tokens;
    p->reply.push_back(id(Control::end));
    p->ids = p->tokens;
    return p;
}

std::unique_ptr<Parser> FakeFront::parser(const Prompt& prompt) const {
    return std::make_unique<FakeParser>(*this, prompt.thinking);
}

}  // namespace fake
