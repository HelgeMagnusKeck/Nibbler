// language.cpp - reading a front's call format (language.h): each text split into bytes and control tokens the way the
// model's tokenizer reads it, and the texts a value must keep out.
#include "server/grammar/language.h"

#include <format>
#include <string_view>

namespace nibbler::grammar {

namespace {

constexpr std::string_view kSpace = " \t\n\r\f\v";

// False when the tokenizer does not give the text back.
bool split(const Front& front, std::string_view text, Pieces& out) {
    std::vector<int32_t> ids;
    front.encode(text, true, ids);
    std::string back;
    for (const int32_t id : ids) {
        const std::string_view b = front.token_bytes(id);
        back += b;
        if (front.special(id)) {
            out.push_back({{}, id});
        } else {
            if (out.empty() || out.back().token >= 0) out.emplace_back();
            out.back().text += b;
        }
    }
    return back == text;
}

// The text without the white space around it when it holds no control token, else nothing.
std::string tag_of(const Pieces& p) {
    if (p.size() != 1 || p[0].token >= 0) return {};
    const std::string& t = p[0].text;
    const size_t a = t.find_first_not_of(kSpace);
    return a == t.npos ? std::string() : t.substr(a, t.find_last_not_of(kSpace) - a + 1);
}

// A character that ends a tag's search in JSON text too: JSON writes it only inside strings, and no escape holds it.
bool guards(char c) {
    const auto u = static_cast<unsigned char>(c);
    if (u <= ' ' || u >= 0x7F || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return false;
    return std::string_view("\"\\{}[],:+-.").find(c) == std::string_view::npos;
}

// What follows a name or key: its first character that is no white space, else its first; 0 for a control token.
char stop(const Pieces& p, char otherwise) {
    if (p.empty()) return otherwise;
    if (p[0].token >= 0) return 0;
    const size_t a = p[0].text.find_first_not_of(kSpace);
    return p[0].text[a == std::string::npos ? 0 : a];
}

std::string problem_of(const Front& front, const CallFormat& f, CallSyntax& c) {
    if (f.open < 0) return "this model does not say how it writes a tool call, so its calls cannot be held to a schema";
    if (!front.special(f.open) || (f.close >= 0 && !front.special(f.close)))
        return "the tokens around this model's tool calls are no control tokens, so its calls cannot be held to a schema";
    const bool blocks = f.arguments == CallFormat::Arguments::blocks;
    bool same = split(front, f.before_name, c.before_name) && split(front, f.after_name, c.after_name) &&
                split(front, f.end, c.end);
    if (blocks)
        same = same && split(front, f.before_key, c.before_key) && split(front, f.after_key, c.after_key) &&
               split(front, f.after_value, c.after_value);
    if (!same) return "this model's tokenizer changes the texts around its tool calls, so its calls cannot be held to a schema";
    if (!blocks) return {};
    if (c.end.empty() && c.close < 0) return "nothing ends this model's tool calls, so they cannot be held to a schema";
    std::string after = tag_of(c.after_value), end = tag_of(c.end);
    if (after.empty() && c.after_value.size() <= 1 && (c.after_value.empty() || c.after_value[0].token < 0))
        return "nothing but white space ends an argument of this model's tool calls, so they cannot be held to a schema";
    for (std::string* t : {&after, &end}) {
        if (t->empty()) continue;
        const char lead = (*t)[0];
        if (!guards(lead) || t->find(lead, 1) != std::string::npos || (!c.tags.empty() && c.tags[0][0] != lead)) {
            c.tags.clear();
            return std::format("no grammar can keep \"{}\" out of the arguments of this model's tool calls, so they cannot be "
                               "held to a schema", *t);
        }
        c.tags.push_back(std::move(*t));
    }
    return {};
}

}  // namespace

char CallSyntax::name_stop() const { return stop(after_name, arguments == CallFormat::Arguments::json ? '{' : 0); }
char CallSyntax::key_stop() const { return stop(after_key, 0); }

Result<std::shared_ptr<const Language>> Language::make(const Front& front) {
    const Facts& facts = front.facts();
    auto l = std::make_shared<Language>();
    Result<std::shared_ptr<const Vocabulary>> v = Vocabulary::make(front);
    if (!v) return std::unexpected(std::move(v.error()));
    l->vocabulary = std::move(*v);
    if (facts.end_ids.empty() || !front.special(facts.end_ids[0]))
        return fail(Fault::broken, "the model names no control token that ends a reply, so no reply can be held to a grammar");
    l->end = facts.end_ids[0];
    const CallFormat& f = facts.calls;
    CallSyntax& c = l->calls;
    c.open = f.open, c.close = f.close, c.arguments = f.arguments;
    c.problem = problem_of(front, f, c);
    l->key = std::format("{:016x} {} {} {} {}", l->vocabulary->fingerprint(), l->end, c.open, c.close,
                         static_cast<int>(c.arguments));
    for (const std::string_view t : {f.before_name, f.after_name, f.before_key, f.after_key, f.after_value, f.end})
        l->key += std::format(" {}:{}", t.size(), t);
    return l;
}

}  // namespace nibbler::grammar
