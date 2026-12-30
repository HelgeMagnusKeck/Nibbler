// tool_calls.cpp - tool calls as GBNF (tool_calls.h, README.md "Tool calls"). A strict tool's arguments follow its
// schema, any other tool's are free; in both, no value holds a text that would end it early.
#include "server/grammar/tool_calls.h"

#include <algorithm>
#include <format>
#include <list>
#include <unordered_map>
#include <vector>

#include "server/grammar/schema_compiler.h"
#include "server/grammar/text_kinds.h"

namespace nibbler::grammar {

namespace {

using gw::CharSet;
using gw::Ex;
using json::Member;
using json::Value;

constexpr int kKeyMax = 128;   // characters of an argument's name in a call that is not strict

// Keywords on a strict tool's parameter object that a format with a block per argument cannot hold to (README.md
// "Tool calls").
constexpr std::string_view kTopUnsupported[] = {
    "anyOf", "oneOf", "allOf", "$ref", "not", "if", "then", "else", "enum", "const", "minProperties",
    "maxProperties", "patternProperties", "propertyNames", "dependentRequired", "dependentSchemas", "dependencies",
    "unevaluatedProperties"};

std::string_view strip(std::string_view s) {
    constexpr std::string_view kSpace = " \t\n\r\f\v";
    const size_t a = s.find_first_not_of(kSpace);
    if (a == std::string_view::npos) return {};
    return s.substr(a, s.find_last_not_of(kSpace) - a + 1);
}

std::string pointer_key(std::string_view k) {
    std::string s;
    for (char c : k) {
        if (c == '~') s += "~0";
        else if (c == '/') s += "~1";
        else s += c;
    }
    return s;
}

bool valid_utf8(std::string_view s) {
    for (size_t i = 0; i < s.size();) {
        uint32_t cp;
        if (!gw::next_utf8(s, i, cp)) return false;
    }
    return true;
}

// Whether what follows `s` in a call can be told from it.
bool writable(std::string_view s, char stop) {
    return !s.empty() && (stop == 0 || s.find(stop) == std::string_view::npos) && valid_utf8(s);
}
std::string unwritable(char stop) {
    return stop == 0 ? std::string("that is empty or no valid text")
                     : std::format("that is empty, no valid text or holds '{}'", stop);
}

// A sequence in the making; texts that follow each other become one literal.
class Sequence {
public:
    Sequence& text(std::string_view t) {
        text_ += t;
        return *this;
    }
    Sequence& pieces(const Pieces& pieces) {
        for (const Piece& p : pieces) {
            if (p.token >= 0) add(gw::tok(p.token));
            else text(p.text);
        }
        return *this;
    }
    Sequence& add(Ex x) {
        flush();
        parts_.push_back(std::move(x));
        return *this;
    }
    Ex done() {
        flush();
        return gw::seq(parts_);
    }

private:
    void flush() {
        if (!text_.empty()) parts_.push_back(gw::lit(text_));
        text_.clear();
    }
    std::string text_;
    std::vector<Ex> parts_;
};

struct Writer {
    gw::Rules& R;
    const CallSyntax& calls;
    detail::SchemaCompiler sc;

    Writer(gw::Rules& r, const CallSyntax& c) : R(r), calls(c), sc(r, SchemaOptions{true}, c.tags) {}

    // Any arguments a reader takes.
    Ex free_args() {
        if (calls.arguments == CallFormat::Arguments::json) return sc.any_object();
        return R.shared("free", [&] {
            std::string stops = "\n";
            if (calls.key_stop()) stops += calls.key_stop();
            if (!calls.tags.empty()) stops += calls.tags[0][0];
            const Ex key = gw::rep(gw::cls(CharSet::all().minus(CharSet::of(stops))), 1, kKeyMax);
            return gw::star(Sequence().pieces(calls.before_key).add(key).pieces(calls.after_key).add(sc.raw_any())
                                .pieces(calls.after_value).done());
        });
    }

    Result<Ex> strict_args(const Tool& t) {
        const std::string where = std::format("tool {}: ", t.name);
        sc.set_context(where);
        const bool blocks = calls.arguments == CallFormat::Arguments::blocks;
        if (!t.parameters) return blocks ? gw::eps() : gw::seq({gw::lit("{"), sc.ws(), gw::lit("}")});
        const Value& p = *t.parameters;
        if (!p.is_object()) return fail("{}#: the parameters must be a JSON schema object", where);
        const Value* type = p.find("type");
        if (type && !(type->is_string() && type->as_string() == "object"))
            return fail("{}#/type: the parameters of a strict tool must be of type object", where);
        return blocks ? strict_blocks(p, where) : strict_json(p, type != nullptr);
    }

    // The arguments as one JSON object: the schema itself.
    Result<Ex> strict_json(const Value& p, bool typed) {
        if (typed) return sc.value(p, p, "#", "");
        std::vector<Member> members(p.members().begin(), p.members().end());
        members.push_back({"type", Value::string("object")});
        untyped.push_back(std::move(members));   // the compiler keeps pointers to the schemas it has seen
        objects.push_back(Value::object(untyped.back()));
        return sc.value(objects.back(), p, "#", "");
    }

    // The arguments as a block each, in the order of the schema's properties.
    Result<Ex> strict_blocks(const Value& p, const std::string& where) {
        for (std::string_view k : kTopUnsupported)
            if (p.find(k)) return fail("{}#/{}: {} on a strict tool's parameters is not supported", where, pointer_key(k), k);
        const Value* props = p.find("properties");
        if (props && !props->is_object()) return fail("{}#/properties: properties must be an object", where);
        const Value* req = p.find("required");
        if (req && !req->is_array()) return fail("{}#/required: required must be a list of names", where);
        for (size_t k = 0; req && k < req->size(); ++k) {
            const Value& r = (*req)[k];
            if (!r.is_string()) return fail("{}#/required/{}: required must be a list of names", where, k);
            if (!props || !props->find(r.as_string()))
                return fail("{}#/required/{}: the required parameter \"{}\" has no schema in properties, which is not "
                            "supported", where, k, r.as_string());
        }
        const auto required = [&](std::string_view key) {
            for (size_t k = 0; req && k < req->size(); ++k)
                if ((*req)[k].as_string() == key) return true;
            return false;
        };
        const char stop = calls.key_stop();
        std::vector<Ex> args;
        std::vector<std::string_view> seen;
        for (const Member& m : props ? props->members() : std::span<const Member>{}) {
            const std::string path = "#/properties/" + pointer_key(m.key);
            if (!writable(m.key, stop))
                return fail("{}{}: a parameter name {} cannot be written in a call", where, path, unwritable(stop));
            for (std::string_view s : seen)
                if (strip(s) == strip(m.key))
                    return fail("{}{}: parameter names that differ only in white space around them are not supported", where,
                                path);
            seen.push_back(m.key);
            const TextKinds kinds = text_kinds(m.value);
            const bool must = required(m.key);
            Result<Ex> value = kinds.text ? sc.raw_text(m.value, p, path, kinds.null) : sc.value(m.value, p, path, "");
            if (!value) {
                if (!must && sc.allows_nothing()) continue;   // an optional parameter that allows nothing: left out
                return value;
            }
            const Ex arg = R.rule("p", Sequence().pieces(calls.before_key).text(m.key).pieces(calls.after_key)
                                           .add(std::move(*value)).pieces(calls.after_value).done(), 0);
            args.push_back(must ? arg : gw::opt(arg));
        }
        return gw::seq(args);
    }

    std::list<std::vector<Member>> untyped;   // schemas made here, which stay where they are
    std::list<Value> objects;
};

Result<> write_call(std::span<const Tool> tools, std::string_view name, const CallSyntax& calls, std::string& gbnf) {
    const char stop = calls.name_stop();
    // of several tools with one name the last counts, as for whoever reads the call
    std::vector<const Tool*> chosen;
    std::unordered_map<std::string_view, size_t> at;
    for (const Tool& t : tools) {
        if (!writable(t.name, stop)) {
            if (t.strict) return fail("tool {}: a name {} cannot be written in a call", t.name, unwritable(stop));
            continue;
        }
        const auto [it, added] = at.try_emplace(t.name, chosen.size());
        if (added) chosen.push_back(&t);
        else chosen[it->second] = &t;
    }
    if (chosen.empty()) return fail("no tool that a call can name");
    gw::Rules rules(name, gbnf);
    Writer w(rules, calls);
    std::vector<Ex> alts;
    for (const Tool* t : chosen) {
        Result<Ex> args = t->strict ? w.strict_args(*t) : Result<Ex>(w.free_args());
        if (!args) return std::unexpected(std::move(args.error()));
        alts.push_back(rules.rule("f", Sequence().text(t->name).pieces(calls.after_name).add(std::move(*args)).done(), 0));
    }
    Sequence body;
    body.pieces(calls.before_name).add(gw::alt(alts)).pieces(calls.end);
    if (calls.close >= 0) body.add(gw::tok(calls.close));
    rules.define(std::string(name), body.done());
    return {};
}

}  // namespace

Result<> tool_call_rules(std::span<const Tool> tools, std::string_view name, const CallSyntax& calls, std::string& gbnf) {
    const size_t start = gbnf.size();
    Result<> written = write_call(tools, name, calls, gbnf);
    if (written) written = gw::check_rules(std::string_view(gbnf).substr(start), name);
    if (!written) gbnf.resize(start);
    return written;
}

Result<> tool_choice_gbnf(std::span<const Tool> tools, int min_calls, int max_calls, const CallSyntax& calls, int32_t end,
                          std::string& gbnf) {
    if (min_calls < 0 || (max_calls >= 0 && max_calls < min_calls))
        return fail(Fault::broken, "tool calls: at least {} and at most {} calls", min_calls, max_calls);
    const size_t start = gbnf.size();
    const Ex blank = gw::rep(gw::cls(CharSet::of(" \t\n")), 0, 4);
    if (max_calls == 0) {
        gw::Rules("root", gbnf).define("root", gw::seq({blank, gw::tok(end)}));
        return {};
    }
    NIBBLER_TRY(tool_call_rules(tools, "call", calls, gbnf));
    const Ex call = gw::seq({gw::tok(calls.open), gw::ref("call")});
    const Ex gap = gw::rep(gw::lit("\n"), 0, 2);
    const Ex more = gw::rep(gw::seq({gap, call}), std::max(0, min_calls - 1), max_calls < 0 ? -1 : max_calls - 1);
    const Ex all = gw::seq({call, more});
    gw::Rules("root", gbnf).define("root", gw::seq({blank, min_calls > 0 ? all : gw::opt(all), gap, gw::tok(end)}));
    Result<> sound = gw::check_rules(std::string_view(gbnf).substr(start), "root");
    if (!sound) gbnf.resize(start);
    return sound;
}

}  // namespace nibbler::grammar
