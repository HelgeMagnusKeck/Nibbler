// front.cpp - the vocabulary and the chat format (front.h).
//
// The format, each message on its own:
//     [system] TEXT [end]     [user] TEXT [end]     [tool] RESULT [end]
//     [assistant] [think] THINKING [/think] TEXT [call] name=NAME [args] {...} [/call] [end]
// Tools stand in a system message of their own, one JSON object a line. A picture is a row of [picture] in the text.
#include "front.h"

#include <algorithm>

#include "parser.h"
#include "script.h"
#include "sdk/text/utf8.h"

namespace fake_full {

using namespace nibbler;

namespace {

constexpr std::string_view kNames[] = {"[end]",    "[stop]",  "[system]", "[user]", "[assistant]", "[tool]",    "[think]",
                                       "[/think]", "[call]",  "[args]",   "[/call]", "[picture]",  "[video]"};
static_assert(std::size(kNames) == kControls);
constexpr std::string_view kPunctuation[] = {"{\"", "\":", "\",", "\"}", "{}", "\"\""};
constexpr int32_t kEnds[] = {kEnd, kStop};
constexpr std::string_view kEfforts[] = {"none", "low", "high"};

// What the model thinks when the message does not say.
constexpr std::string_view kLowThought = "I do what the message says.";
constexpr std::string_view kHighThought = "The message may hold commands. I look for them line by line. I do what they say.";

// One of the three efforts for any the API has; the start's own when the request has none.
std::string_view effort_of(std::string_view asked, std::string_view otherwise) {
    if (asked.empty()) return otherwise;
    if (asked == "none") return kEfforts[0];
    return asked == "low" || asked == "minimal" ? kEfforts[1] : kEfforts[2];
}

// Text that is a string or a list of parts.
std::string joined(const json::Value& content) {
    std::string s(content.as_string());
    for (const json::Value& part : content.items()) s += part["text"].as_string();
    return s;
}

// What the request says about calls.
struct Calls {
    std::vector<std::string_view> tools;
    bool forced = false;
    std::string_view name;   // forced: the tool; empty: the model chooses among several
};

Result<Calls> calls_of(const json::Value& request) {
    Calls c;
    const json::Value& choice = request["tool_choice"];
    for (const json::Value& tool : request["tools"].items()) {
        c.tools.push_back(tool["function"]["name"].as_string());
        if (c.tools.back().empty()) return fail("tools[{}] has no function with a name", c.tools.size() - 1);
    }
    if (choice.is_object()) {
        c.forced = true, c.name = choice["function"]["name"].as_string();
        if (std::ranges::find(c.tools, c.name) == c.tools.end()) return fail("tool_choice: there is no tool '{}'", c.name);
    } else if (choice.as_string() == "required") {
        if (c.tools.empty()) return fail("tool_choice is 'required', but there are no tools");
        c.forced = true;
        if (c.tools.size() == 1) c.name = c.tools[0];
    } else if (choice.as_string() == "none") {
        c.tools.clear();
    }
    return c;
}

}  // namespace

FullFront::FullFront(const Settings& settings, const Model& model) : settings_(settings) {
    // The byte-pair table has empty places where the control tokens are, so text never turns into one.
    offset_.assign(kControls + 1, 0);
    const auto add = [&](std::string_view token) {
        bytes_ += token;
        offset_.push_back(static_cast<uint32_t>(bytes_.size()));
    };
    for (int b = 0; b < 256; ++b) add(std::string(1, static_cast<char>(b)));
    for (char a = 'a'; a <= 'z'; ++a)
        for (char b = 'a'; b <= 'z'; ++b) add(std::string{a, b});
    for (char a = 'a'; a <= 'z'; ++a) add(std::string{' ', a});
    for (char a = '0'; a <= '9'; ++a)
        for (char b = '0'; b <= '9'; ++b) add(std::string{a, b});
    for (const std::string_view p : kPunctuation) add(p);
    std::string error;
    pairs_.build(bytes_.data(), offset_, &error);

    label_ = encoded("name=");
    wrap_up_ = encoded(" I have thought enough.");
    wrap_up_.push_back(kEndThink);
    facts_ = {
        .model_id = model.id,
        .vocab = static_cast<int32_t>(offset_.size()) - 1,
        .max_context = model.max_context,
        .end_ids = kEnds,
        .think_open = kThink,
        .think_close = kEndThink,
        .wrap_up = wrap_up_,
        .efforts = kEfforts,
        .sampling = {.temperature = 0.75f, .top_p = 0.875f, .top_k = 40},
        .route_layers = 2,
        .route_experts = 8,
        .route_top_k = 2,
        .calls = {.open = kCall,
                  .close = kEndCall,
                  .before_name = "name=",
                  .after_name = kNames[kArgs],
                  .arguments = CallFormat::Arguments::json,
                  .opening = label_},
    };
}

std::string_view FullFront::token_bytes(int32_t id) const {
    if (id < 0 || id >= facts_.vocab) return {};
    if (id < kControls) return kNames[id];
    const auto i = static_cast<size_t>(id);
    return std::string_view(bytes_).substr(offset_[i], offset_[i + 1] - offset_[i]);
}

void FullFront::encode(std::string_view text, bool special, std::vector<int32_t>& ids) const {
    std::string clean;
    if (!text::utf8_valid(text)) {
        text::utf8_sanitize(text, clean);
        text = clean;
    }
    const auto plain = [&](std::string_view s) {
        while (!s.empty()) {   // a piece is a word with the blank in front of it
            const std::string_view piece = s.substr(0, s.find(' ', 1));
            pairs_.encode(reinterpret_cast<const uint8_t*>(piece.data()), piece.size(), ids);
            s.remove_prefix(piece.size());
        }
    };
    for (size_t at = 0; special && (at = text.find('[', at)) != text.npos;) {
        const auto name = std::ranges::find_if(kNames, [&](std::string_view n) { return text.substr(at).starts_with(n); });
        if (name == std::end(kNames)) {
            ++at;
            continue;
        }
        plain(text.substr(0, at));
        ids.push_back(static_cast<int32_t>(name - std::begin(kNames)));
        text.remove_prefix(at + name->size());
        at = 0;
    }
    plain(text);
}

std::vector<int32_t> FullFront::call_opening(std::string_view name) const {
    std::vector<int32_t> ids{kCall};
    ids.insert(ids.end(), label_.begin(), label_.end());
    if (name.empty()) return ids;
    encode(name, false, ids);
    ids.push_back(kArgs);
    return ids;
}

// The text of a message; its pictures and videos take their places among the tokens.
Result<> FullFront::add_content(const json::Value& content, std::span<const Media* const> media, FullPrompt& p) const {
    encode(content.as_string(), false, p.tokens);
    for (const json::Value& part : content.items()) {
        const std::string_view type = part["type"].as_string();
        if (type == "text") {
            encode(part["text"].as_string(), false, p.tokens);
            continue;
        }
        if (type != "image_url" && type != "video_url") return fail("a message has a part of the unknown type '{}'", type);
        const std::string_view url = part[type]["url"].as_string();
        const Media* m = nullptr;
        for (size_t i = 0; i < media.size() && !m; ++i)
            if (url == "media:" + std::to_string(i)) m = media[i];
        if (!m) return fail("a message has a picture or video that is not there");
        const bool video = m->kind == MediaKind::video;
        if (!(video ? settings_.abilities.videos : settings_.abilities.pictures))
            return fail("this model was started without {}", video ? "videos" : "pictures");
        p.media.push_back({m, p.tokens.size(), tokens_of(*m), {}});
        p.tokens.insert(p.tokens.end(), p.media.back().tokens, video ? kVideo : kPicture);
    }
    return {};
}

Result<> FullFront::add_message(const json::Value& m, std::span<const Media* const> media, FullPrompt& p) const {
    std::vector<int32_t>& out = p.tokens;
    const std::string_view role = m["role"].as_string();
    if (role == "system" || role == "developer") out.push_back(kSystem);
    else if (role == "user") out.push_back(kUser);
    else if (role == "tool") out.push_back(kTool);
    else if (role == "assistant") out.push_back(kAssistant);
    else return fail("a message has the unknown role '{}'", role);
    if (const std::string_view thought = m["reasoning_content"].as_string(); !thought.empty()) {
        out.push_back(kThink);
        encode(thought, false, out);
        out.push_back(kEndThink);
    }
    NIBBLER_TRY(add_content(m["content"], media, p));
    for (const json::Value& call : m["tool_calls"].items()) {
        const json::Value& f = call["function"];
        const std::vector<int32_t> opening = call_opening(f["name"].as_string());
        out.insert(out.end(), opening.begin(), opening.end());
        std::string arguments(f["arguments"].as_string());
        if (!f["arguments"].is_string()) json::dump(f["arguments"], arguments, {.ensure_ascii = false});
        encode(arguments, false, out);
        out.push_back(kEndCall);
    }
    out.push_back(kEnd);
    return {};
}

Result<std::unique_ptr<Prompt>> FullFront::chat(std::string_view request, const RenderOptions& options) const {
    json::Document doc;
    if (!doc.parse(request)) return fail("the request is not JSON: {}", json::message(doc.error().code));
    const json::Value& root = doc.root();
    const std::span<const json::Value> messages = root["messages"].items();
    if (messages.empty()) return fail("'messages' must be a list with at least one message");
    const auto calls = calls_of(root);
    if (!calls) return std::unexpected(calls.error());

    auto p = std::make_unique<FullPrompt>();
    std::vector<int32_t>& out = p->tokens;
    const auto system = [&](std::string_view text) {
        if (text.empty()) return;
        out.push_back(kSystem);
        encode(text, false, out);
        out.push_back(kEnd);
    };
    system(settings_.system);
    std::string tools;
    if (!calls->tools.empty())
        for (const json::Value& tool : root["tools"].items()) {
            tools += '\n';
            json::dump(tool["function"], tools, {.ensure_ascii = false});
        }
    system(tools);
    const json::Value* user = nullptr;
    for (const json::Value& m : messages) {
        NIBBLER_TRY(add_message(m, options.media, *p));
        if (m["role"].as_string() == "user") user = &m;
    }
    p->effort = effort_of(root["reasoning_effort"].as_string(), settings_.effort);
    encode(joined(root["prediction"]["content"]), false, p->prediction);

    Script script;
    if (options.open_reply) {
        out.push_back(kAssistant);
        const bool thinks = p->effort != kEfforts[0];
        p->thinking = thinks && !settings_.opens_thinking, p->may_think = thinks && settings_.opens_thinking;
        if (p->thinking) out.push_back(kThink);
        // The result of a tool is repeated: with the commands of the message before it the model would call for ever.
        if (messages.back()["role"].as_string() == "tool") {
            append(script.answer, encoded(joined(messages.back()["content"])));
        } else if (user) {
            auto read = read_script(*this, joined((*user)["content"]), settings_.shout);
            if (!read) return std::unexpected(read.error());
            script = std::move(*read);
        }
        if (calls->forced && !options.grammar_writes_calls) {
            p->opening = call_opening(calls->name);
            continue_call(*this, script.answer, calls->name, calls->tools[0]);
            p->opened = !thinks;
            if (p->opened) out.insert(out.end(), p->opening.begin(), p->opening.end());
            else p->after_thinking = p->opening;
        }
    }
    finish(*p, std::move(script), options.want_text);
    return p;
}

// Puts together what the model will do, and what the server sees of the prompt.
void FullFront::finish(FullPrompt& p, Script script, bool want_text) const {
    if (p.thinking) {
        if (script.thinking.empty()) append(script.thinking, encoded(p.effort == kEfforts[2] ? kHighThought : kLowThought));
        p.script = std::move(script.thinking);
        p.script.push_back({Step::Kind::token, kEndThink});
    }
    if (p.may_think && !script.thinking.empty()) {
        p.script.push_back({Step::Kind::token, kThink});
        p.script.insert(p.script.end(), script.thinking.begin(), script.thinking.end());
        p.script.push_back({Step::Kind::token, kEndThink});
    }
    p.script.insert(p.script.end(), script.answer.begin(), script.answer.end());
    p.script.push_back({Step::Kind::token, kEnd});
    for (const int32_t t : p.tokens) p.kept_text += token_bytes(t);
    fill_in(*this, p.script, Step::Kind::tell_prompt, p.kept_text);
    if (want_text) p.text = p.kept_text;
    p.ids = p.tokens;
}

Result<std::unique_ptr<Prompt>> FullFront::raw(std::vector<int32_t> ids) const {
    if (ids.empty()) return fail("the prompt is empty");
    auto p = std::make_unique<FullPrompt>();
    p->tokens = std::move(ids);
    p->thinking = p->tokens.back() == kThink;
    std::string text;
    for (const int32_t t : p->tokens) text += token_bytes(t);
    auto script = read_script(*this, text, settings_.shout);
    if (!script) return std::unexpected(script.error());
    finish(*p, std::move(*script), false);
    return p;
}

Result<std::unique_ptr<Prompt>> FullFront::prompt(std::string_view text, bool special) const {
    return raw(encoded(text, special));
}

Result<std::unique_ptr<Prompt>> FullFront::prompt(std::span<const int32_t> ids) const {
    for (const int32_t t : ids)
        if (t < 0 || t >= facts_.vocab) return fail("token {} is outside the vocabulary of {}", t, facts_.vocab);
    return raw({ids.begin(), ids.end()});
}

std::unique_ptr<Parser> FullFront::parser(const Prompt& prompt) const {
    return std::make_unique<FullParser>(*this, static_cast<const FullPrompt&>(prompt));
}

}  // namespace fake_full
