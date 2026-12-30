// call_grammar_tests.cpp - the tool-call grammars (server/grammar/tool_calls.h) against a reader of calls written apart
// (test_model.h): calls drawn from the grammar by the reference recognizer, split into tokens and read back, must name
// an offered tool and give exactly the arguments the text meant, valid by the strict tools' schemas; hand-made values
// full of '<' and almost-tags, free and constrained (pattern, lengths), taken exactly when they hold no tag; whole
// answers of min..max calls; the same calls in formats with JSON arguments; strict-mode errors.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "sdk/json/json.h"
#include "server/grammar/text_kinds.h"
#include "server/grammar/tool_calls.h"
#include "tests/grammar/gbnf_oracle.h"
#include "tests/grammar/schema_check.h"
#include "tests/grammar/test_model.h"
#include "tests/grammar/tool_set.h"

namespace {

using namespace nibbler;
using grammar::oracle::Grammar;
using grammar::Tool;
using grammar::oracle::kToken;
using grammar::test::Form;
using grammar::test::TestModel;
using grammar::test::ReadCall;
using grammar::test::good;

constexpr int kCalls = 3000, kHostile = 5000, kAnswers = 600;   // samples per part

int g_checks = 0, g_failed = 0;

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    if (g_failed <= 60) std::printf("  FAIL %s\n", what.c_str());
}

std::string shorten(std::string s, size_t n = 300) {
    std::string t;
    for (char c : s) t += c == '\n' ? std::string("\\n") : std::string(1, c);
    return t.size() > n ? t.substr(0, n) + "..." : t;
}

struct Tools {
    std::string text{grammar::test::kTools};
    json::Document doc;
    std::vector<Tool> all;
    Tools() {
        doc.parse(text);
        for (const json::Value& t : doc.root().items()) {
            const json::Value& f = t["function"];
            all.push_back({f["name"].as_string(), f.find("parameters"), f["strict"].as_bool(), ""});
        }
    }
    const Tool* find(std::string_view name) const {
        for (const Tool& t : all)
            if (t.name == name) return &t;
        return nullptr;
    }
    bool strict(std::string_view name) const { return find(name) && find(name)->strict; }
    grammar::test::TextKind kind(std::string_view tool, std::string_view key) const {
        const Tool* t = find(tool);
        const json::Value* s = t && t->parameters ? (*t->parameters)["properties"].find(key) : nullptr;
        const grammar::TextKinds k = s ? grammar::text_kinds(*s) : grammar::TextKinds{};
        return {k.text, k.null};
    }
    static grammar::test::TextKind kind_of(const void* self, std::string_view tool, std::string_view key) {
        return static_cast<const Tools*>(self)->kind(tool, key);
    }
};

// Symbols to token ids: text runs as the front splits them, token markers as they are.
std::vector<int32_t> to_tokens(const TestModel& model, std::span<const int32_t> syms) {
    std::vector<int32_t> out;
    std::string run;
    for (int32_t s : syms) {
        if (s < kToken) {
            run += static_cast<char>(s);
            continue;
        }
        model.front.encode(run, false, out);
        run.clear();
        out.push_back(s - kToken);
    }
    model.front.encode(run, false, out);
    return out;
}

std::string_view strip(std::string_view s) {
    const size_t a = s.find_first_not_of(" \t\n\r\f\v");
    if (a == std::string_view::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\n\r\f\v") - a + 1);
}

std::vector<ReadCall> read(const TestModel& model, const Tools& tools, std::span<const int32_t> ids, std::string& content) {
    return read_reply(model, ids, Tools::kind_of, &tools, content);
}

// What a call body in blocks (after <tool_call>, through "</function>\n") means, read by hand on the grammar's own terms: the
// name, then blocks whose values end at the first "\n</parameter>\n" (the grammar keeps the tags out of values),
// each value text or JSON by text_kinds.h. False when the body is not of that form or (`repeated`) a key comes
// twice, which free calls may do.
bool expected_call(const Tools& tools, std::string_view body, std::string& name, std::string& args_json,
                   bool& repeated) {
    repeated = false;
    if (!body.starts_with("\n<function=")) return false;
    size_t at = std::string_view("\n<function=").size();
    const size_t gt = body.find(">\n", at);
    if (gt == std::string_view::npos) return false;
    name.assign(body.substr(at, gt - at));
    at = gt + 2;
    std::vector<std::string> keys;
    args_json = "{";
    while (body.substr(at).starts_with("<parameter=")) {
        at += std::string_view("<parameter=").size();
        const size_t kg = body.find(">\n", at);
        if (kg == std::string_view::npos) return false;
        const std::string key(body.substr(at, kg - at));
        if (std::find(keys.begin(), keys.end(), key) != keys.end()) {
            repeated = true;
            return false;
        }
        keys.push_back(key);
        at = kg + 2;
        const size_t end = body.find("\n</parameter>\n", at);
        if (end == std::string_view::npos) return false;
        const std::string_view v = body.substr(at, end - at);
        at = end + std::string_view("\n</parameter>\n").size();
        const grammar::test::TextKind kinds = tools.kind(name, key);
        std::string value;
        json::Document d;
        if (kinds.text) {
            if (kinds.null && strip(v) == "null") value = "null";
            else json::dump(json::Value::string(v), value, {.ensure_ascii = false});
        } else if (d.parse(v)) {
            json::dump(d.root(), value, {.ensure_ascii = false});
        } else {
            json::dump(json::Value::string(v), value, {.ensure_ascii = false});
        }
        if (keys.size() > 1) args_json += ", ";
        json::dump(json::Value::string(key), args_json, {.ensure_ascii = false});
        args_json += ": " + value;
    }
    args_json += "}";
    return body.substr(at) == "</function>\n";
}

// One call in blocks checked: the reader's reading equals the hand reading; a strict tool's arguments hold to its schema.
void check_call(const TestModel& model, const Tools& tools, std::string_view body, const std::string& what) {
    std::string name, want;
    bool repeated;
    const bool formed = expected_call(tools, body, name, want, repeated);
    if (!formed && !(repeated && !tools.strict(name))) {
        expect(false, what + ": body not of the call form: " + shorten(std::string(body)));
        return;
    }
    std::vector<int32_t> ids{model.open};
    model.front.encode(body, false, ids);
    ids.push_back(model.close);
    ids.push_back(model.end);
    std::string content;
    const std::vector<ReadCall> calls = read(model, tools, ids, content);
    if (calls.size() != 1 || !calls[0].complete || calls[0].name != name) {
        expect(false, what + ": the reader read " + std::to_string(calls.size()) + " calls from " + shorten(std::string(body)));
        return;
    }
    if (!formed) {   // a free call with a repeated key: its name and JSON arguments only
        grammar::check::Node got;
        expect(grammar::check::read_json(calls[0].arguments, got), what + ": arguments not JSON: " + shorten(calls[0].arguments));
        return;
    }
    grammar::check::Node got, exp;
    const bool parsed = grammar::check::read_json(calls[0].arguments, got) && grammar::check::read_json(want, exp);
    expect(parsed && grammar::check::same(got, exp),
           what + ": arguments " + shorten(calls[0].arguments) + " vs " + shorten(want) + " from " + shorten(std::string(body)));
    if (parsed && tools.strict(name)) {
        const json::Value& params = *tools.find(name)->parameters;
        std::string why;
        expect(grammar::check::validate(params, params, got, why),
               what + ": arguments not valid: " + why + " " + shorten(calls[0].arguments));
    }
}

// A strict tool's arguments, whatever the format: valid by its schema.
void check_arguments(const Tools& tools, const ReadCall& call, const std::string& what) {
    const Tool* t = tools.find(call.name);
    if (!t || !t->strict) return;
    grammar::check::Node n;
    std::string why;
    expect(grammar::check::read_json(call.arguments, n) && grammar::check::validate(*t->parameters, *t->parameters, n, why),
           what + ": arguments of " + call.name + " not valid: " + why + " " + shorten(call.arguments));
}

Grammar::GenOptions gen_options() {
    Grammar::GenOptions o;
    o.max_len = 1500;
    o.bmp_only = sizeof(wchar_t) == 2;
    return o;
}

void test_random_calls(const TestModel& model, const Tools& tools, size_t& rules, size_t& bytes, double& us) {
    std::string gbnf, err;
    const bool ok = good(grammar::tool_call_rules(tools.all, "call", model.language->calls, gbnf), err);
    expect(ok, "tool_call_rules: " + err);
    if (!ok) return;
    rules = static_cast<size_t>(std::count(gbnf.begin(), gbnf.end(), '\n'));
    bytes = gbnf.size();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) {
        std::string again;
        good(grammar::tool_call_rules(tools.all, "call", model.language->calls, again), err);
    }
    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10;
    Grammar g;
    if (!g.load(gbnf, err, "call")) {
        expect(false, "oracle load: " + err);
        return;
    }
    std::mt19937_64 rng(31);
    std::vector<int> per_tool(tools.all.size(), 0);
    const auto options = gen_options();
    for (int i = 0; i < kCalls; ++i) {
        const std::vector<int32_t> s = g.generate(rng, options);
        if (s.empty() || s.back() != kToken + model.close) {
            expect(false, "a generated call does not end in </tool_call>");
            continue;
        }
        const std::string body = grammar::oracle::text(std::span(s).first(s.size() - 1));
        for (size_t t = 0; t < tools.all.size(); ++t)
            if (body.starts_with("\n<function=" + std::string(tools.all[t].name) + ">")) ++per_tool[t];
        check_call(model, tools, body, "random call " + std::to_string(i));
    }
    std::string spread;
    for (size_t t = 0; t < per_tool.size(); ++t)
        spread += std::string(t ? ", " : "") + std::string(tools.all[t].name) + " " + std::to_string(per_tool[t]);
    std::printf("  %d calls: %s\n", kCalls, spread.c_str());
    for (int n : per_tool) expect(n > 0, "every tool is drawn");

    // the grammar refuses what the strict schemas refuse
    const char* refused[] = {
        "\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n",
        "\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n<parameter=unit>\nkelvin\n</parameter>\n</function>\n",
        "\n<function=get_weather>\n<parameter=unit>\ncelsius\n</parameter>\n<parameter=location>\nParis\n</parameter>\n</function>\n",
        "\n<function=read_file>\n<parameter=path>\n\n</parameter>\n</function>\n",
        "\n<function=read_file>\n<parameter=path>\na\n</parameter>\n<parameter=limit>\n0\n</parameter>\n</function>\n",
        "\n<function=read_file>\n<parameter=path>\na\n</parameter>\n<parameter=extra>\n1\n</parameter>\n</function>\n",
        "\n<function=read_file>\n<parameter=path>\na</parameter>b\n</parameter>\n</function>\n",
        "\n<function=unknown>\n</function>\n",
        "\n<function=no_args>\n<parameter=x>\n1\n</parameter>\n</function>\n",
        "\n<function=create_event>\n<parameter=title>\nt\n</parameter>\n<parameter=when>\n2026-12-22 10:00\n</parameter>\n"
        "<parameter=attendees>\n[]\n</parameter>\n<parameter=duration_minutes>\n30\n</parameter>\n<parameter=location>\nnull\n"
        "</parameter>\n<parameter=priority>\nlow\n</parameter>\n</function>\n",
        "\n<function=create_event>\n<parameter=title>\nt\n</parameter>\n<parameter=when>\n2026-12-22T10:00:00Z\n</parameter>\n"
        "<parameter=attendees>\n[]\n</parameter>\n<parameter=duration_minutes>\n20\n</parameter>\n<parameter=location>\nnull\n"
        "</parameter>\n<parameter=priority>\nlow\n</parameter>\n</function>\n",
        "\n<function=set_config>\n<parameter=settings>\n{\"theme\": \"blue\"}\n</parameter>\n</function>\n",
        "\n<function=run_shell>\n<parameter=command>\nls</function>\n</parameter>\n</function>\n",
        "\n<function=write_markup>\n<parameter=tag>\n</function>\n</parameter>\n<parameter=snippet>\nx\n</parameter>\n"
        "<parameter=notes>\nn\n</parameter>\n<parameter=lines>\n[]\n</parameter>\n</function>\n",
        "\n<function=write_markup>\n<parameter=tag>\n<b>\n</parameter>\n<parameter=snippet>\nx\n</parameter>\n"
        "<parameter=notes>\nn\n</parameter>\n<parameter=lines>\n[\"</parameter>\"]\n</parameter>\n</function>\n",
        "\n<function=write_markup>\n<parameter=tag>\n<b>\n</parameter>\n<parameter=snippet>\nx</function>\n</parameter>\n"
        "<parameter=notes>\nn\n</parameter>\n<parameter=lines>\n[]\n</parameter>\n</function>\n",
    };
    for (const char* r : refused) {
        std::vector<int32_t> in = grammar::oracle::symbols(r);
        in.push_back(kToken + model.close);
        expect(!g.match(in), std::string("refused: ") + shorten(r));
    }
    const char* accepted[] = {
        "\n<function=get_weather>\n<parameter=location>\nBogotá, Colombia\n</parameter>\n<parameter=unit>\ncelsius\n"
        "</parameter>\n</function>\n",
        "\n<function=read_file>\n<parameter=path>\nconfig/server.toml\n</parameter>\n</function>\n",
        "\n<function=no_args>\n</function>\n",
        "\n<function=run_shell>\n<parameter=command>\necho \"<b>\" </param\n</parameter>\n<parameter=whatever>\n1\n"
        "</parameter>\n</function>\n",
        "\n<function=create_event>\n<parameter=title>\nStand-up\n</parameter>\n<parameter=when>\n2026-12-22T10:00:00+01:00\n"
        "</parameter>\n<parameter=attendees>\n[\"a@b.de\", \"c.d@e.org\"]\n</parameter>\n<parameter=duration_minutes>\n45\n"
        "</parameter>\n<parameter=location>\nnull\n</parameter>\n<parameter=priority>\nhigh\n</parameter>\n</function>\n",
        "\n<function=set_config>\n<parameter=settings>\n{\"theme\": \"dark\", \"extras\": {\"a\": \"b\"}}\n</parameter>\n"
        "<parameter=profile>\n{\"name\": \"x\", \"tags\": []}\n</parameter>\n<parameter=html>\n{\"body\": \"<p>\\u003c/parameter>\"}\n"
        "</parameter>\n</function>\n",
        "\n<function=write_markup>\n<parameter=tag>\n</div>\n</parameter>\n<parameter=snippet>\nif (a < b && v<int>()) </b>\n"
        "</parameter>\n<parameter=notes>\na > b, div\n</parameter>\n<parameter=lines>\n[\"<b>x</b>\", \"a < b\"]\n"
        "</parameter>\n</function>\n",
        "\n<function=write_markup>\n<parameter=tag>\n</para>\n</parameter>\n<parameter=snippet>\n<p>a</p></para></functio\n"
        "</parameter>\n<parameter=notes>\n</div>\n</paramete</parameterx>\n</parameter>\n<parameter=lines>\n"
        "[\"</p>\", \"</function\\u003e\"]\n</parameter>\n</function>\n",
    };
    for (const char* a : accepted) {
        std::vector<int32_t> in = grammar::oracle::symbols(a);
        in.push_back(kToken + model.close);
        expect(g.match(in), std::string("accepted: ") + shorten(a));
        check_call(model, tools, a, "hand call");
    }
}

size_t code_points(std::string_view s) {
    size_t n = 0;
    for (char c : s) n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    return n;
}

bool holds_tag(std::string_view s) {
    return s.find("</parameter>") != std::string_view::npos || s.find("</function>") != std::string_view::npos;
}

// write_markup's strings keep out the whole call tags and nothing else (server/grammar/schema_guard.h): the tag pattern, the snippet (maxLength 60),
// the notes (maxLength 700) and the lines (maxLength 40, JSON).
constexpr int kSnippetCut = 12, kNotesCut = 12, kLinesCut = 12;

// The call tags cut to `cut` characters.
std::vector<std::string> cut_tags(int cut) {
    std::vector<std::string> t;
    for (std::string_view tag : {std::string_view("</parameter>"), std::string_view("</function>")})
        t.emplace_back(tag.substr(0, std::min(tag.size(), static_cast<size_t>(cut))));
    return t;
}

bool holds_cut(std::string_view s, int cut) {
    for (const std::string& t : cut_tags(cut))
        if (s.find(t) != std::string_view::npos) return true;
    return false;
}

// JSON text with each character that would complete a tag (as cut) written as its \u escape: the spelling a
// constrained JSON string inside a call takes for such a value.
std::string guarded(std::string_view text, int cut) {
    const std::vector<std::string> tags = cut_tags(cut);
    std::string out, tail;
    for (char c : text) {
        const std::string cand = tail + c;
        bool done = false;
        for (const std::string& t : tags) done = done || cand.ends_with(t);
        if (done) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned char>(c));
            out += buf;
            tail.clear();
        } else {
            out += c;
            tail = cand.size() > 16 ? cand.substr(cand.size() - 16) : cand;
        }
    }
    return out;
}

// The same almost-tags in write_markup's constrained parameters: a pattern with '<' in it, a short and a long
// maxLength, and short JSON strings in an array.
void test_constrained_values(const TestModel& model, const Tools& tools, const Grammar& g,
                             std::span<const char* const> pieces) {
    std::mt19937_64 rng(91);
    std::uniform_int_distribution<size_t> pick(0, pieces.size() - 1), len(0, 8);
    const char* tag_pieces[] = {"/", "p", "a", "r", "m", "e", "t", "f", "u", "n", "c", "i", "o", "x", "parameter",
                                "function", "/parameter", "/function", "/paramete", "/functio", "<", ">", " "};
    std::uniform_int_distribution<size_t> pick_tag(0, std::size(tag_pieces) - 1), tag_len(0, 4);
    int accepted[4] = {}, tried[4] = {};
    for (int i = 0; i < kHostile; ++i) {
        const int which = i % 4;
        std::string v;
        if (which == 0) {
            v = "<";
            for (size_t k = tag_len(rng); k-- > 0;) v += tag_pieces[pick_tag(rng)];
            v += ">";
        } else {
            for (size_t k = len(rng); k-- > 0;) v += pieces[pick(rng)];
        }
        std::string tag = "<b>", snippet = "x", notes = "n", lines = "[]";
        bool want = false;
        std::string spelled;   // lines: the guarded spelling, also taken
        switch (which) {
            case 0: {
                tag = v;
                const std::string inner = v.substr(1, v.size() - 2);
                const bool shape = !inner.empty() && inner.size() <= 12 &&
                                   inner.find_first_not_of("abcdefghijklmnopqrstuvwxyz/") == std::string::npos;
                want = shape && !holds_tag(v);
                break;
            }
            case 1:
                snippet = v;
                want = !holds_cut(v, kSnippetCut) && code_points(v) <= 60;
                break;
            case 2:
                notes = v;
                want = !holds_cut(v, kNotesCut) && code_points(v) <= 700;
                break;
            default: {
                std::string j;
                json::dump(json::Value::string(v), j, {.ensure_ascii = false});
                lines = "[" + j + "]";
                const bool valid = code_points(v) <= 40 && v.find('\n') == std::string::npos;
                want = valid && !holds_cut(j, kLinesCut);
                if (valid && holds_cut(j, kLinesCut)) spelled = "[" + guarded(j, kLinesCut) + "]";
            }
        }
        const auto body_of = [&](const std::string& l) {
            return "\n<function=write_markup>\n<parameter=tag>\n" + tag + "\n</parameter>\n<parameter=snippet>\n" + snippet +
                   "\n</parameter>\n<parameter=notes>\n" + notes + "\n</parameter>\n<parameter=lines>\n" + l +
                   "\n</parameter>\n</function>\n";
        };
        const std::string body = body_of(lines);
        std::vector<int32_t> in = grammar::oracle::symbols(body);
        in.push_back(kToken + model.close);
        const bool m = g.match(in);
        ++tried[which];
        expect(m == want, "constrained value " + std::to_string(which) + " " + shorten(v) + (m ? " accepted" : " refused"));
        if (m) {
            ++accepted[which];
            check_call(model, tools, body, "constrained value");
        }
        if (!spelled.empty()) {
            const std::string b2 = body_of(spelled);
            std::vector<int32_t> in2 = grammar::oracle::symbols(b2);
            in2.push_back(kToken + model.close);
            const bool m2 = g.match(in2);
            expect(m2, "constrained JSON string with a \\u escape " + shorten(spelled) + " refused");
            if (m2) check_call(model, tools, b2, "constrained JSON string with a \\u escape");
        }
    }
    std::printf("  constrained values (accepted / tried): tag pattern %d / %d, maxLength 60 %d / %d, maxLength 700 %d / %d, "
                "JSON strings %d / %d; all accepted read back\n", accepted[0], tried[0], accepted[1], tried[1], accepted[2],
                tried[2], accepted[3], tried[3]);
}

// Values built from almost-tags: the grammar takes those without a tag, and they are read back exactly.
void test_hostile_values(const TestModel& model, const Tools& tools) {
    std::string gbnf, err;
    if (!good(grammar::tool_call_rules(tools.all, "call", model.language->calls, gbnf), err)) return;
    Grammar g;
    if (!g.load(gbnf, err, "call")) return;
    const char* pieces[] = {"<", "</", "<function=read_file>", "<function=x>", "<parameter=path>", "<parameter=new_string>",
                            "</parameter", "</function", "</parameter>", "</function>", "\n", " ", "a", "null", "</tool_call>",
                            "<tool_call>", "\\", "\"", "é", ">", "/", "</par", "<</", "\n</parameter>", "<parameter=",
                            "</param", "</paramete", "</functio", "<<", "<</parameter", "</parameter >", "</ parameter>",
                            "</PARAMETER>", "</parameterx", "<b>", "a < b", "vector<int>", "</div>"};
    std::mt19937_64 rng(77);
    std::uniform_int_distribution<size_t> pick(0, std::size(pieces) - 1), len(0, 6);
    int accepted = 0, refused = 0;
    for (int i = 0; i < kHostile; ++i) {
        std::string v;
        const size_t n = len(rng);
        for (size_t k = 0; k < n; ++k) v += pieces[pick(rng)];
        const bool tag = v.find("</parameter>") != std::string::npos || v.find("</function>") != std::string::npos;
        const std::string body = "\n<function=edit_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=old_string>\n" +
                                 v + "\n</parameter>\n<parameter=new_string>\n" + v +
                                 "x\n</parameter>\n</function>\n";
        std::vector<int32_t> in = grammar::oracle::symbols(body);
        in.push_back(kToken + model.close);
        const bool m = g.match(in);
        expect(m == !tag, "hostile value " + shorten(v) + (m ? " accepted" : " refused"));
        if (m) {
            ++accepted;
            check_call(model, tools, body, "hostile value");
        } else {
            ++refused;
        }
    }
    std::printf("  %d hostile values: %d accepted and read back, %d refused (they hold a tag)\n", kHostile, accepted,
                refused);
    // the same inside a JSON string (set_config's html.body): '<' as it is unless it starts a tag, \u003c always
    int json_accepted = 0;
    for (int i = 0; i < kHostile / 4; ++i) {
        std::string v;
        const size_t n = len(rng);
        for (size_t k = 0; k < n; ++k) v += pieces[pick(rng)];
        std::string plain;
        json::dump(json::Value::string(v), plain, {.ensure_ascii = false});
        std::string escaped;
        for (char c : plain) escaped += c == '<' ? std::string("\\u003c") : std::string(1, c);
        for (int form = 0; form < 2; ++form) {
            const std::string& j = form ? escaped : plain;
            const bool tag = j.find("</parameter>") != std::string::npos || j.find("</function>") != std::string::npos;
            const std::string body = "\n<function=set_config>\n<parameter=settings>\n{\"theme\": \"light\"}\n</parameter>\n"
                                     "<parameter=profile>\n{\"name\": \"n\", \"tags\": []}\n</parameter>\n"
                                     "<parameter=html>\n{\"body\": " + j + "}\n</parameter>\n</function>\n";
            std::vector<int32_t> in = grammar::oracle::symbols(body);
            in.push_back(kToken + model.close);
            const bool m = g.match(in);
            expect(m == !tag, "hostile JSON string " + shorten(j) + (m ? " accepted" : " refused"));
            if (m) {
                json_accepted += form == 0;
                check_call(model, tools, body, "hostile JSON string");
            }
        }
    }
    std::printf("  %d hostile JSON strings: %d accepted as written, all accepted with \\u003c, read back\n", kHostile / 4,
                json_accepted);
    test_constrained_values(model, tools, g, pieces);
}

// Whole answers: min..max calls, then the end token.
void test_choice(const TestModel& model, const Tools& tools) {
    struct Case {
        int min, max;
        bool named;
    };
    const Case cases[] = {{1, 1, false}, {1, 3, false}, {0, 2, false}, {2, -1, false}, {1, 1, true}, {0, 0, false}};
    std::mt19937_64 rng(3);
    const bool blocks = model.front.facts().calls.arguments == CallFormat::Arguments::blocks;
    for (const Case& c : cases) {
        std::vector<Tool> specs = tools.all;
        if (c.named) specs = {tools.all[1]};   // read_file
        std::string gbnf, err;
        const bool ok = good(grammar::tool_choice_gbnf(specs, c.min, c.max, model.language->calls, model.end, gbnf), err);
        const std::string label = "choice " + std::to_string(c.min) + ".." + std::to_string(c.max) + (c.named ? " named" : "");
        expect(ok, label + ": " + err);
        if (!ok) continue;
        Grammar g;
        if (!g.load(gbnf, err)) {
            expect(false, label + ": oracle load: " + err);
            continue;
        }
        int seen_min = 1 << 30, seen_max = 0;
        for (int i = 0; i < kAnswers; ++i) {
            const std::vector<int32_t> s = g.generate(rng, gen_options());
            const std::vector<int32_t> ids = to_tokens(model, s);
            std::string content;
            const std::vector<ReadCall> calls = read(model, tools, ids, content);
            const int n = static_cast<int>(calls.size());
            const int opens = static_cast<int>(std::count(s.begin(), s.end(), kToken + model.open));
            seen_min = std::min(seen_min, n);
            seen_max = std::max(seen_max, n);
            bool fine = n == opens && n >= c.min && (c.max < 0 || n <= c.max) && !s.empty() && s.back() == kToken + model.end &&
                        strip(content).empty();
            for (const ReadCall& call : calls) {
                fine = fine && call.complete && tools.find(call.name);
                if (c.named) fine = fine && call.name == "read_file";
                check_arguments(tools, call, label);
            }
            expect(fine, label + ": answer " + shorten(grammar::oracle::text(s)) + " read as " + std::to_string(n) + " calls");
            // in blocks: each call's body read exactly
            size_t at = 0;
            for (int k = 0; blocks && k < opens; ++k) {
                const auto open = std::find(s.begin() + static_cast<std::ptrdiff_t>(at), s.end(), kToken + model.open);
                const auto close = std::find(open, s.end(), kToken + model.close);
                check_call(model, tools, grammar::oracle::text(std::vector<int32_t>(open + 1, close)), label);
                at = static_cast<size_t>(close - s.begin());
            }
        }
        std::printf("  %s: %d answers, %d to %d calls\n", label.c_str(), kAnswers, seen_min, seen_max);
        // one call too many (or too few) is refused
        if (c.max > 0) {
            std::vector<int32_t> one;
            while (true) {
                one = g.generate(rng, gen_options());
                if (std::count(one.begin(), one.end(), kToken + model.open) == 1) break;
            }
            const auto first = std::find(one.begin(), one.end(), kToken + model.open);
            const auto last = std::find(first, one.end(), kToken + (model.close >= 0 ? model.close : model.end));
            const std::vector<int32_t> call(first, model.close >= 0 ? last + 1 : last);
            std::vector<int32_t> many;
            for (int k = 0; k <= c.max; ++k) many.insert(many.end(), call.begin(), call.end());
            many.push_back(kToken + model.end);
            expect(!g.match(many), label + ": " + std::to_string(c.max + 1) + " calls refused");
        }
        if (c.min > 0) {
            std::vector<int32_t> none = grammar::oracle::symbols("\n");
            none.push_back(kToken + model.end);
            expect(!g.match(none), label + ": no call refused");
        }
        // what always opens a call of the named tool is a prefix the grammar allows
        if (c.named && blocks) {
            std::vector<int32_t> in{kToken + model.open};
            for (int32_t b : grammar::oracle::symbols("\n<function=read_file>\n")) in.push_back(b);
            expect(g.prefix(in), label + ": the opening <tool_call>\\n<function=read_file>\\n is allowed");
        }
    }
}

void test_errors(const TestModel& model, const Tools& tools) {
    struct Case {
        const char* tools;
        const char* error;
    };
    const Case cases[] = {
        {R"([{"name":"a>b","strict":true,"parameters":{"type":"object","properties":{}}}])", "a>b"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"a":{"type":"string"}},"required":["a","b"]}}])",
         "tool t: #/required/1"},
        {R"([{"name":"t","strict":true,"parameters":{"anyOf":[{"type":"object"}]}}])", "tool t: #/anyOf"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"a":{"type":"string"}," a":{"type":"string"}}}}])",
         "tool t: #/properties/ a"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"string","pattern":"^a</parameter>$"}}}}])",
         "tool t: #/properties/x/pattern"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"when":{"type":"string","format":"idn-hostname"}}}}])",
         "tool t: #/properties/when/format"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"array"}}])", "tool t: #/type"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"k>":{"type":"string"}}}}])",
         "tool t: #/properties/k>"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"a":{"type":"string","enum":["x</parameter>y"]}}}}])",
         "tool t: #/properties/a/enum"},
        {R"([])", "no tool"},
    };
    for (const Case& c : cases) {
        std::string text = c.tools;
        json::Document d;
        if (!d.parse(text)) {
            expect(false, std::string("error case text: ") + c.tools);
            continue;
        }
        std::vector<Tool> specs;
        for (const json::Value& t : d.root().items())
            specs.push_back({t["name"].as_string(), t.find("parameters"), t["strict"].as_bool(), ""});
        std::string gbnf, err;
        const bool ok = good(grammar::tool_call_rules(specs, "call", model.language->calls, gbnf), err);
        expect(!ok && err.find(c.error) != std::string::npos && gbnf.empty(),
               std::string("error: ") + c.tools + " -> \"" + err + "\", want \"" + c.error + "\"");
    }
    // the same tools without strict compile (free arguments)
    std::vector<Tool> loose = tools.all;
    for (auto& s : loose) s.strict = false;
    std::string gbnf, err;
    expect(good(grammar::tool_call_rules(loose, "call", model.language->calls, gbnf), err), "all tools free: " + err);
    // min/max checks
    expect(!grammar::tool_choice_gbnf(tools.all, 2, 1, model.language->calls, model.end, gbnf), "max below min refused");
    expect(!grammar::tool_choice_gbnf(tools.all, -1, 1, model.language->calls, model.end, gbnf), "negative min refused");
}

// ---- arguments as one JSON object ----

void test_json_calls(const TestModel& model, const Tools& tools) {
    const CallFormat& f = model.front.facts().calls;
    std::string gbnf, err;
    Grammar g;
    if (!good(grammar::tool_call_rules(tools.all, "call", model.language->calls, gbnf), err) || !g.load(gbnf, err, "call")) {
        expect(false, "JSON calls: " + err);
        return;
    }
    // the symbols of a call's body
    const auto body = [&](std::string_view name, std::string_view arguments) {
        std::vector<int32_t> ids, syms;
        model.front.encode(f.before_name, true, ids);
        model.front.encode(name, false, ids);
        model.front.encode(f.after_name, true, ids);
        model.front.encode(arguments, false, ids);
        model.front.encode(f.end, true, ids);
        if (f.close >= 0) ids.push_back(f.close);
        for (const int32_t id : ids) {
            if (model.front.special(id)) syms.push_back(kToken + id);
            else
                for (const char c : model.bytes(id)) syms.push_back(static_cast<uint8_t>(c));
        }
        return syms;
    };
    std::mt19937_64 rng(5);
    std::vector<int> drawn(tools.all.size(), 0);
    for (int i = 0; i < kCalls / 2; ++i) {
        std::vector<int32_t> s = g.generate(rng, gen_options());
        s.insert(s.begin(), kToken + model.open);
        s.push_back(kToken + model.end);
        std::string content;
        const std::vector<ReadCall> calls = read(model, tools, to_tokens(model, s), content);
        const bool one = calls.size() == 1 && calls[0].complete && tools.find(calls[0].name) && content.empty();
        expect(one, "JSON call " + std::to_string(i) + " not read: " + shorten(grammar::oracle::text(s)));
        if (!one) continue;
        ++drawn[static_cast<size_t>(tools.find(calls[0].name) - tools.all.data())];
        check_arguments(tools, calls[0], "JSON call");
        json::Document d;
        expect(d.parse(calls[0].arguments) && d.root().is_object(), "JSON call: " + shorten(calls[0].arguments));
    }
    for (const int n : drawn) expect(n > 0, "JSON calls: every tool is drawn");
    struct Case {
        const char *name, *arguments;
        bool want;
    };
    const Case cases[] = {
        {"get_weather", R"({"location": "Paris", "unit": "celsius"})", true},
        {"get_weather", R"({"location":"</parameter> </function> {\"}","unit":"celsius"})", true},
        {"get_weather", R"({"location": "Paris"})", false},
        {"get_weather", R"({"location": "Paris", "unit": "kelvin"})", false},
        {"read_file", R"({"path": "a", "limit": 2000})", true},
        {"read_file", R"({"path": "a", "limit": 2001})", false},
        {"read_file", R"({"path": ""})", false},
        {"no_args", "{}", true},
        {"no_args", R"({"x": 1})", false},
        {"set_config", R"({"settings": {"theme": "dark"}, "profile": {"name": "x", "tags": []}, "html": {"body": "<p>"}})", true},
        {"set_config", R"({"settings": {"theme": "dark"}, "profile": {"name": "x"}, "html": {"body": "<p>"}})", false},
        {"run_shell", R"({"command": 5, "whatever": [null]})", true},   // not strict: any object
        {"run_shell", R"([1])", false},
        {"unknown", "{}", false},
    };
    for (const Case& c : cases)
        expect(g.match(body(c.name, c.arguments)) == c.want,
               std::string("JSON call ") + c.name + " " + c.arguments + (c.want ? " refused" : " accepted"));

    // schemas that say less or more than a list of properties
    json::Document d;
    const std::string text = R"([{"properties":{"kids":{"type":"array","items":{"$ref":"#"}},"n":{"type":"integer"}},
        "required":["n"],"additionalProperties":false},
        {"type":"object","anyOf":[{"properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false},
        {"properties":{"b":{"type":"string"}},"required":["b"],"additionalProperties":false}]},
        {"type":"array"}])";
    if (!d.parse(text)) return expect(false, "JSON calls: schema text");
    const Tool own[] = {{"untyped", &d.root()[size_t{0}], true, ""}, {"either", &d.root()[1], true, ""}, {"bare", nullptr, true, ""}};
    gbnf.clear();
    if (!good(grammar::tool_call_rules(own, "call", model.language->calls, gbnf), err) || !g.load(gbnf, err, "call"))
        return expect(false, "JSON calls: own schemas: " + err);
    expect(g.match(body("untyped", R"({"kids": [{"n": 1}], "n": 2})")), "a schema without a type is an object's");
    expect(!g.match(body("untyped", R"({"kids": [{}], "n": 2})")), "and a reference to it holds");
    expect(!g.match(body("untyped", "3")), "and nothing else than an object");
    expect(g.match(body("either", R"({"a": 1})")) && g.match(body("either", R"({"b": "x"})")) &&
               !g.match(body("either", R"({"a": "x"})")), "anyOf over the arguments");
    expect(g.match(body("bare", "{}")) && !g.match(body("bare", R"({"a": 1})")), "no schema: no arguments");
    const Tool wrong[] = {{"list", &d.root()[2], true, ""}};
    gbnf.clear();
    expect(!good(grammar::tool_call_rules(wrong, "call", model.language->calls, gbnf), err) && err.starts_with("tool list: #/type"),
           "arguments that are no object: " + err);
}

// Call formats no grammar can hold say so; the texts to keep out follow from the format.
void test_formats() {
    const TestModel blocks(Form::blocks), bare(Form::bare), named(Form::named);
    const std::vector<std::string> tags = {"</parameter>", "</function>"};
    expect(blocks.language->calls.tags == tags && blocks.language->calls.problem.empty(), "blocks: the texts that end a value");
    expect(bare.language->calls.tags.empty() && bare.language->calls.problem.empty(), "bare: nothing to keep out");
    expect(named.language->calls.tags.empty() && named.language->calls.problem.empty(), "named: nothing to keep out");
    expect(blocks.language->calls.name_stop() == '>' && bare.language->calls.name_stop() == 0 &&
               named.language->calls.name_stop() == '"', "what a tool's name must not hold");
    expect(blocks.language->key != bare.language->key && bare.language->key != named.language->key, "keys of their own");
    expect(bare.vocabulary.fingerprint() == named.vocabulary.fingerprint() &&
               bare.vocabulary.fingerprint() != blocks.vocabulary.fingerprint(), "fingerprints follow the vocabulary");
    struct Other : grammar::test::TestFront {
        explicit Other(const CallFormat& f) : TestFront(Form::blocks), changed(TestFront::facts()) { changed.calls = f; }
        const Facts& facts() const override { return changed; }
        Facts changed;
    };
    const CallFormat usual = blocks.front.facts().calls;
    struct Case {
        const char* what;
        CallFormat format;
        bool possible;
        size_t tags;
    };
    std::vector<Case> cases;
    const auto with = [&](const char* what, bool possible, size_t n, auto&& change) {
        CallFormat f = usual;
        change(f);
        cases.push_back({what, f, possible, n});
    };
    with("no opening token", false, 0, [](CallFormat& f) { f.open = -1; });
    with("an opening token of text", false, 0, [&](CallFormat& f) { f.open = blocks.byte_id['a']; });
    with("no closing token", true, 2, [](CallFormat& f) { f.close = -1; });
    with("nothing after a value but a line break", false, 0, [](CallFormat& f) { f.after_value = "\n"; });
    with("a value ended by a letter", false, 0, [](CallFormat& f) { f.after_value = "end"; });
    with("a value ended by a quote", false, 0, [](CallFormat& f) { f.after_value = "\"\n"; });
    with("two tags that begin differently", false, 0, [](CallFormat& f) { f.end = "@end\n"; });
    with("a tag with its first character twice", false, 0, [](CallFormat& f) { f.after_value = "<<\n"; });
    with("a value ended by a control token", true, 1, [](CallFormat& f) { f.after_value = "<|image|>"; });
    with("other tags", true, 2, [](CallFormat& f) { f.after_value = " @stop\n", f.end = "@end!"; });
    for (const Case& c : cases) {
        const auto l = grammar::Language::make(Other(c.format));
        expect(l && (*l)->calls.problem.empty() == c.possible && (*l)->calls.tags.size() == c.tags,
               std::string("format: ") + c.what + ": " + (l ? (*l)->calls.problem : l.error().message));
    }
}

}  // namespace

int main() {
    const Tools tools;
    const auto t0 = std::chrono::steady_clock::now();
    size_t rules = 0, bytes = 0;
    double us = 0;
    const auto section = [&](const char* name, auto&& fn) {
        const int before = g_failed, checks = g_checks;
        const auto s = std::chrono::steady_clock::now();
        std::printf("%s\n", name);
        fn();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
        std::printf("  %d checks, %d failed, %.1f s\n", g_checks - checks, g_failed - before, sec);
    };
    const TestModel blocks(Form::blocks), bare(Form::bare), named(Form::named);
    section("formats", [] { test_formats(); });
    section("random calls in blocks", [&] { test_random_calls(blocks, tools, rules, bytes, us); });
    section("hostile values in blocks", [&] { test_hostile_values(blocks, tools); });
    for (const TestModel* m : {&blocks, &bare, &named}) {
        const char* form = m == &blocks ? "blocks" : m == &bare ? "bare JSON" : "named JSON";
        if (m != &blocks) section((std::string("calls as ") + form).c_str(), [&] { test_json_calls(*m, tools); });
        section((std::string("tool choice, ") + form).c_str(), [&] { test_choice(*m, tools); });
    }
    section("errors", [&] { test_errors(blocks, tools); });
    std::printf("grammar of the %zu test tools: %zu rules, %zu bytes, written in %.0f us (mean of 10)\n", tools.all.size(),
                rules, bytes, us);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%d checks, %d failed, %.1f s\n%s\n", g_checks, g_failed, sec, g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}
