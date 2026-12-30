// structured_tests.cpp - structured output as the routes use it (server/grammar/structured.h): the answer format's
// fields and their errors, what each kind of request is held to, the grammar texts, and the cache: its bounds, its keys,
// two models in one cache, errors that name the request's field, and one compile for requests that come together.
#include <chrono>
#include <cstdio>
#include <latch>
#include <string>
#include <thread>
#include <vector>

#include "sdk/json/json.h"
#include "server/grammar/structured.h"
#include "tests/grammar/test_model.h"

using namespace nibbler;
using namespace nibbler::grammar;
using nibbler::grammar::test::Form;
using nibbler::grammar::test::TestModel;

namespace {

int g_checks = 0, g_failed = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAILED %s\n", what.c_str());
}

// A JSON text that stays with its document.
struct Text {
    std::string text;
    json::Document doc;
    explicit Text(std::string t) : text(std::move(t)) { check(doc.parse(text), "test JSON: " + text); }
    const json::Value& root() const { return doc.root(); }
};

std::vector<Tool> tools_of(const Text& body) {
    std::vector<Tool> out;
    for (const json::Value& t : body.root().items())
        out.push_back({t["name"].as_string(), t.find("parameters"), t["strict"].as_bool(),
                       "tools[" + std::to_string(out.size()) + "].function.parameters"});
    return out;
}

// Whether the grammar takes the whole reply; the text's control tokens are written by name.
bool takes(const Grammar& g, const TestModel& m, std::string_view reply) {
    std::vector<int32_t> ids;
    m.front.encode(reply, true, ids);
    const auto s = g.start();
    for (const int32_t id : ids)
        if (!s->accept(id)) return false;
    return s->done();
}

// ---- the format's fields ----

void test_format_fields() {
    struct Case {
        const char* what;
        std::string body;
        AnswerFormat::Kind kind = AnswerFormat::Kind::text;
        bool schema = false, strict = false;
        std::string error = {};   // how the refusal begins; empty: accepted
    };
    using K = AnswerFormat::Kind;
    const std::string sch = R"({"type": "object", "properties": {"a": {"type": "string"}}})";
    const std::string box = R"({"response_format": {"type": "json_schema", "json_schema": )";
    const std::vector<Case> cases = {
        {"none", "{}"},
        {"null", R"({"response_format": null})"},
        {"text", R"({"response_format": {"type": "text"}})"},
        {"json_object", R"({"response_format": {"type": "json_object"}})", K::json_object},
        {"json_object with a schema", R"({"response_format": {"type": "json_object", "schema": )" + sch + "}}", K::json_object, true},
        {"json_schema strict", box + R"({"name": "x", "schema": )" + sch + R"(, "strict": true, "description": "d"}}})",
         K::json_schema, true, true},
        {"json_schema not strict", box + R"({"name": "x", "schema": )" + sch + "}}}", K::json_schema, true},
        {"json_schema, the fields beside type",
         R"({"response_format": {"type": "json_schema", "name": "x", "strict": true, "schema": )" + sch + "}}", K::json_schema, true, true},
        {"not an object", R"({"response_format": "json"})", K::text, false, false, "text.format: expected an object"},
        {"unknown type", R"({"response_format": {"type": "xml"}})", K::text, false, false, "text.format.type: expected"},
        {"json_schema without schema", R"({"response_format": {"type": "json_schema"}})", K::text, false, false,
         "text.format.schema: send"},
        {"json_schema box without schema", box + R"({"name": "x"}}})", K::text, false, false, "text.format.json_schema.schema: send"},
        {"schema not an object", box + R"({"schema": 5}}})", K::text, false, false, "text.format.json_schema.schema: expected"},
        {"strict not a boolean", box + R"({"schema": {}, "strict": "yes"}}})", K::text, false, false,
         "text.format.json_schema.strict: expected a boolean"},
        {"name not a string", box + R"({"schema": {}, "name": 5}}})", K::text, false, false,
         "text.format.json_schema.name: expected a string"},
        {"json_schema not an object", box + R"("x"}})", K::text, false, false, "text.format.json_schema: expected"},
        {"json_object schema not an object", R"({"response_format": {"type": "json_object", "schema": []}})", K::text, false, false,
         "text.format.schema: expected"},
    };
    for (const Case& c : cases) {
        const Text body(c.body);
        const Result<AnswerFormat> f = read_answer_format(body.root(), "text.format", false);
        if (c.error.empty())
            check(f && f->kind == c.kind && (f->schema != nullptr) == c.schema && f->strict == c.strict && f->param == "text.format",
                  std::string("format ") + c.what + (f ? "" : ": " + f.error().message));
        else
            check(!f && f.error().message.starts_with(c.error) && f.error().fault == Fault::request,
                  std::string("format ") + c.what + " refused: " + (f ? "accepted" : f.error().message));
    }
    const Text silent(box + R"({"schema": {}}}})");
    const Result<AnswerFormat> f = read_answer_format(silent.root(), "output_config.format", true);
    check(f && f->strict, "strict_default counts when the format does not say");
}

// ---- plans ----

struct Given {
    Text schema_text{R"({"type": "object"})"};
    AnswerFormat text, json, schema;
    std::vector<Tool> plain = {{"read_file", nullptr, false, "tools[0].function.parameters"},
                               {"run", nullptr, false, "tools[1].function.parameters"}};
    std::vector<Tool> mixed = {{"read_file", nullptr, false, "tools[0].function.parameters"},
                               {"run", nullptr, true, "tools[1].function.parameters"}};
    Given() {
        json.kind = AnswerFormat::Kind::json_object;
        schema.kind = AnswerFormat::Kind::json_schema;
        schema.schema = &schema_text.root();
        json.param = schema.param = "response_format";
    }
};

void test_plans(const TestModel& m) {
    const Given g;
    using C = ToolChoice;
    using S = Shape;
    using B = GrammarStart;
    std::string param;
    const CallSyntax& calls = m.language->calls;
    const auto plan = [&](const AnswerFormat& f, std::span<const Tool> tools, C choice, std::string_view forced, bool parallel,
                          bool thinking) { return make_plan(f, tools, choice, forced, parallel, thinking, calls, param).value(); };
    struct Case {
        const char* what;
        Plan p;
        S shape;
        B start = B::reply;
        int32_t trigger = -1;
        size_t tools = 0;
        int min_calls = 0, max_calls = -1;
    };
    const std::vector<Case> cases = {
        {"json_object, thinking", plan(g.json, {}, C::automatic, {}, true, true), S::answer, B::after_thinking},
        {"json_object, thinking off", plan(g.json, {}, C::automatic, {}, true, false), S::answer},
        {"json_schema, tool_choice none", plan(g.schema, g.mixed, C::none, {}, true, false), S::answer},
        {"json_schema with tools, auto", plan(g.schema, g.plain, C::automatic, {}, true, true), S::answer_or_calls, B::after_thinking,
         -1, 2},
        {"strict tool, auto", plan(g.text, g.mixed, C::automatic, {}, true, true), S::one_call, B::trigger, m.open, 2},
        {"strict tool, none", plan(g.text, g.mixed, C::none, {}, true, true), S::none},
        {"plain tools, auto", plan(g.text, g.plain, C::automatic, {}, true, false), S::none},
        {"required, a strict tool among two", plan(g.text, g.mixed, C::required, {}, true, false), S::calls, B::reply, -1, 2, 1, -1},
        {"required, not parallel, thinking", plan(g.text, g.mixed, C::required, {}, false, true), S::calls, B::after_thinking, -1, 2,
         1, 1},
        {"named strict tool (one call)", plan(g.text, g.mixed, C::named, "run", true, false), S::calls, B::reply, -1, 1, 1, 1},
        {"named plain tool (another strict)", plan(g.text, g.mixed, C::named, "read_file", true, false), S::none},
        {"required, plain tools", plan(g.json, g.plain, C::required, {}, true, false), S::none},
        {"required with a format and a strict tool", plan(g.schema, g.mixed, C::required, {}, true, false), S::calls, B::reply, -1, 2,
         1, -1},
        {"text, no tools", plan(g.text, {}, C::automatic, {}, true, true), S::none},
        {"json_schema with tools, not parallel", plan(g.schema, g.plain, C::automatic, {}, false, false), S::answer_or_calls, B::reply,
         -1, 2, 0, 1},
        {"strict tool, auto, not parallel", plan(g.text, g.mixed, C::automatic, {}, false, true), S::one_call, B::trigger, m.open, 2,
         0, 1},
    };
    for (const Case& c : cases)
        check(c.p.shape == c.shape &&
                  (c.shape == S::none || (c.p.start == c.start && c.p.trigger == c.trigger && c.p.tools.size() == c.tools &&
                                          c.p.min_calls == c.min_calls && c.p.max_calls == c.max_calls)),
              std::string("plan ") + c.what + ": " + std::string(shape_name(c.p.shape)));
    const Plan named = plan(g.text, g.mixed, C::named, "run", true, false);
    check(named.tools.size() == 1 && named.tools[0] == 1, "a named choice covers its tool alone");

    // a model whose calls no grammar can hold
    CallSyntax none;
    none.problem = "this model writes no calls";
    Result<Plan> r = make_plan(g.text, g.mixed, C::automatic, {}, true, true, none, param);
    check(!r && param == "tools[1].function.parameters" && r.error().message == param + ": this model writes no calls",
          "a strict tool without a call format: " + param);
    r = make_plan(g.schema, g.plain, C::automatic, {}, true, true, none, param);
    check(!r && param == "response_format", "a format with tools without a call format: " + param);
    check(make_plan(g.schema, {}, C::automatic, {}, true, true, none, param).has_value() &&
              make_plan(g.text, g.plain, C::required, {}, true, true, none, param).has_value(),
          "no call to hold: no error");

    // our own rules head the text, the writers' rules follow
    struct Head {
        const char* what;
        Plan p;
        const char* head;   // null: the text begins with a rule of the writers
    };
    const std::vector<Head> heads = {
        {"format with tools", plan(g.schema, g.mixed, C::automatic, {}, true, false),
         "root ::= root-ws ( answer root-ws | root-call ( root-ws root-call )* ) <[END]>\nroot-call ::= <[OPEN]> call\n"
         "root-ws ::= [ \\t\\n]{0,16}\n"},
        {"format with tools, not parallel", plan(g.schema, g.mixed, C::automatic, {}, false, false),
         "root ::= root-ws ( answer | root-call ) root-ws <[END]>\nroot-call ::= <[OPEN]> call\n"},
        {"strict tool, not parallel", plan(g.text, g.mixed, C::automatic, {}, false, false),
         "root ::= call root-ws <[END]>\nroot-ws ::= [ \\t\\n]{0,16}\n"},
        {"strict tool", plan(g.text, g.mixed, C::automatic, {}, true, false), nullptr},
    };
    for (const Head& h : heads) {
        const Result<std::string> t = grammar_text(h.p, g.schema, g.mixed, *m.language, param);
        check(t && (h.head ? t->starts_with(m.with_ids(h.head)) : !t->starts_with("root ::= root-ws") && !t->starts_with("root ::= call ")),
              std::string("grammar text, ") + h.what + ": " + (t ? t->substr(0, 120) : t.error().message));
    }
    const Result<std::string> nothing = grammar_text(plan(g.text, {}, C::automatic, {}, true, true), g.text, {}, *m.language, param);
    check(nothing && nothing->empty(), "no plan, no text");
}

// What the grammar of each shape takes, in each call format.
void test_shapes(const TestModel& m) {
    const Text tools_text(R"([{"name": "add", "strict": true, "parameters": {"type": "object", "properties": {"n": {"type": "integer"}},
        "required": ["n"], "additionalProperties": false}}, {"name": "say", "parameters": {"type": "object"}}])");
    const std::vector<Tool> tools = tools_of(tools_text);
    const Text schema(R"({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false})");
    AnswerFormat format, text;
    format.kind = AnswerFormat::Kind::json_schema;
    format.schema = &schema.root();
    format.param = "response_format";
    const CallFormat& f = m.front.facts().calls;
    const auto call = [&](std::string_view name, std::string_view n) {
        std::string s(f.before_name);
        s.append(name).append(f.after_name);
        if (f.arguments == CallFormat::Arguments::json) s.append("{\"n\": ").append(n).append("}");
        else s.append(f.before_key).append("n").append(f.after_key).append(n).append(f.after_value);
        s.append(f.end);
        if (f.close >= 0) s.append(m.bytes(f.close));
        return s;
    };
    const std::string open(m.bytes(m.open)), end(m.bytes(m.end)), good = call("add", "5"), bad = call("add", "\"x\""),
        free = call("say", "\"x\""), answer = "{\"ok\": true}";
    Cache cache;
    std::string param;
    const auto grammar = [&](const AnswerFormat& a, ToolChoice choice, bool parallel) {
        const Plan p = make_plan(a, tools, choice, "add", parallel, false, m.language->calls, param).value();
        Result<std::shared_ptr<const Grammar>> g = cache.get(p, a, tools, *m.language, param);
        check(g.has_value(), "a grammar: " + (g ? "" : g.error().message));
        return *g;
    };
    auto g = grammar(format, ToolChoice::automatic, true);
    check(takes(*g, m, answer + end) && takes(*g, m, "\n" + answer + "\n" + end), "answer or calls: the answer");
    check(takes(*g, m, open + good + end) && takes(*g, m, open + good + "\n" + open + free + end), "answer or calls: calls");
    check(!takes(*g, m, answer + open + good + end) && !takes(*g, m, open + bad + end) && !takes(*g, m, "{\"ok\": 1}" + end) &&
              !takes(*g, m, end), "answer or calls: never both, no wrong call, no wrong answer, not nothing");
    g = grammar(format, ToolChoice::automatic, false);
    check(takes(*g, m, open + good + end) && !takes(*g, m, open + good + open + good + end), "answer or one call");
    g = grammar(text, ToolChoice::automatic, true);
    check(takes(*g, m, good) && takes(*g, m, free) && !takes(*g, m, bad) && !takes(*g, m, good + end),
          "a call the model opened: over with the call");
    g = grammar(text, ToolChoice::automatic, false);
    check(takes(*g, m, good + end) && !takes(*g, m, good), "the only call allowed: the reply ends with it");
    g = grammar(text, ToolChoice::required, true);
    check(takes(*g, m, open + free + "\n" + open + good + end) && !takes(*g, m, end) && !takes(*g, m, answer + end), "required: calls only");
    g = grammar(text, ToolChoice::named, true);
    check(takes(*g, m, open + good + end) && !takes(*g, m, open + free + end) && !takes(*g, m, open + good + open + good + end),
          "named: one call of that tool");
}

// ---- the cache ----

void test_lru() {
    Lru<const int> c(3, 1000);
    const auto a = std::make_shared<const int>(1), b = std::make_shared<const int>(2);
    check(!c.find("a"), "lru: a miss");
    c.insert("a", a, 100);
    check(c.find("a") == a && c.count() == 1 && c.bytes() == 101, "lru: a hit, the key's bytes counted");
    c.insert("b", b, 100);
    c.insert("c", std::make_shared<const int>(3), 100);
    c.find("a");
    c.insert("d", std::make_shared<const int>(4), 100);
    check(!c.find("b") && c.find("a") && c.find("c") && c.find("d") && c.evictions() == 1, "lru: the least recently used goes");
    check(b.use_count() == 1 && a.use_count() == 2, "lru: what goes is let go");
    c.insert("e", std::make_shared<const int>(5), 800);
    check(c.bytes() <= 1000 && c.find("e") && c.evictions() >= 2, "lru: the byte bound");
    check(!c.insert("f", std::make_shared<const int>(6), 2000) && !c.find("f"), "lru: larger than the bound is not kept");
    check(*c.insert("e", std::make_shared<const int>(7), 10) == 5, "lru: a key keeps its first value");
}

void test_keys(const TestModel& m, const TestModel& other_model) {
    const std::string sent =
        R"([{"name": "note", "strict": true, "parameters": {"type": "object", "properties": {"title": {"type": "string", "maxLength": 80},
        "tags": {"type": "array", "items": {"type": "string", "maxLength": 20}}}, "required": ["title", "tags"],
        "additionalProperties": false}}, {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}])";
    std::string changed = sent;
    changed.replace(changed.find("80"), 2, "81");
    const Text a(sent), b(sent), other(changed);   // the same request twice, and another
    const std::vector<Tool> ta = tools_of(a), tb = tools_of(b), to = tools_of(other), swapped = {ta[1], ta[0]};
    std::vector<Tool> loose = ta;
    loose[0].strict = false;
    const Text sa(R"({"type": "object", "properties": {"x": {"type": "integer"}}})"), sb(R"({"type": "object", "properties": {"x": {"type": "number"}}})");
    AnswerFormat text, fa, fb, fa_loose;
    fa.kind = fb.kind = fa_loose.kind = AnswerFormat::Kind::json_schema;
    fa.schema = fa_loose.schema = &sa.root();
    fb.schema = &sb.root();
    fa.strict = fb.strict = true;
    std::string param;
    const auto plan = [&](const AnswerFormat& f, std::span<const Tool> tools, ToolChoice choice, bool parallel) {
        return make_plan(f, tools, choice, {}, parallel, false, m.language->calls, param).value();
    };
    const auto key = [&](const Plan& p, const AnswerFormat& f, std::span<const Tool> t) { return grammar_key(p, f, t, *m.language); };
    const Plan calls = plan(text, ta, ToolChoice::required, true), one = plan(text, ta, ToolChoice::required, false);
    const Plan answer = plan(fa, {}, ToolChoice::automatic, true), both = plan(fa, ta, ToolChoice::automatic, true);
    const std::string k = key(calls, text, ta);
    check(!k.empty() && k == key(calls, text, tb), "key: the same tools in another request");
    check(k != key(calls, text, to) && k != key(calls, text, swapped) && k != key(calls, text, loose) && k != key(one, text, ta),
          "key: a schema, the order, strict and the number of calls each change it");
    check(key(calls, fa, ta) == k, "key: calls only: the format does not enter it");
    check(key(answer, fa, {}) != key(answer, fb, {}) && key(answer, fa, {}) != key(answer, fa_loose, {}) &&
              key(answer, fa, ta) == key(answer, fa, {}), "key: an answer: its schema and strict, not the tools");
    check(key(both, fa, ta) != key(both, fb, ta) && key(both, fa, ta) != key(both, fa, to), "key: an answer or calls: both");
    check(k != grammar_key(calls, text, ta, *other_model.language), "key: the model");

    Cache c;
    Report r;
    const auto g1 = c.get(calls, text, ta, *m.language, param, &r).value();
    check(!r.hit && !r.text_hit && r.compile_ms > 0 && r.compile.states > 0 && r.text_bytes > 0, "get: written and compiled");
    const auto g2 = c.get(calls, text, tb, *m.language, param, &r).value();
    check(r.hit && r.text_hit && g1 == g2, "get: the same request again: nothing to do");
    const auto g3 = c.get(calls, text, to, *m.language, param, &r).value();
    check(!r.hit && !r.text_hit && g3 != g1, "get: another schema");
    const Cache::Stats s = c.stats();
    check(s.grammars == 2 && s.hits == 1 && s.misses == 2 && s.compiles == 2 && s.failures == 0 && s.texts == 2 && s.text_hits == 1 &&
              s.text_misses == 2 && s.bytes > 0 && s.text_bytes > 0 && s.compile_ms > 0, "get: the counters");
    // another model with the same request
    const auto g4 = c.get(calls, text, ta, *other_model.language, param, &r).value();
    check(!r.hit && !r.text_hit && g4 != g1, "get: another model gets its own grammar");
    // the same text for two vocabularies
    const std::string plain = "root ::= \"a\"+\n";
    const auto p1 = c.compile(plain, m.language->vocabulary).value(), p2 = c.compile(plain, other_model.language->vocabulary).value();
    check(p1 != p2 && c.compile(plain, m.language->vocabulary).value() == p1, "compile: one text, two vocabularies, two grammars");
    std::vector<uint32_t> bits(m.words);
    std::vector<int32_t> l1, l2;
    p1->start()->fill(bits, l1, m.vocab);
    p2->start()->fill(bits, l2, other_model.vocab);
    bool own = !l1.empty() && !l2.empty();
    for (const int32_t id : l1) own = own && m.bytes(id).find_first_not_of('a') == std::string_view::npos;
    for (const int32_t id : l2) own = own && other_model.bytes(id).find_first_not_of('a') == std::string_view::npos;
    check(own, "compile: each with its own ids");

    // small limits
    Cache small({.grammars = 1, .texts = 1});
    check(small.get(calls, text, ta, *m.language, param).has_value() &&
              small.get(calls, text, to, *m.language, param).has_value(), "limits: both compiled");
    check(small.stats().grammars == 1 && small.stats().texts == 1 && small.stats().evictions == 1 && small.stats().text_evictions == 1,
          "limits: the first grammar and its text went");
    check(g1->start() != nullptr, "a grammar outlives the cache's interest");
    Plan none;
    check(c.get(none, text, {}, *m.language, param).value() == nullptr, "get: no plan, no grammar");
}

void test_errors(const TestModel& m) {
    Cache c;
    std::string param;
    const auto get = [&](const AnswerFormat& f, std::span<const Tool> tools, ToolChoice choice) {
        const Plan p = make_plan(f, tools, choice, {}, true, false, m.language->calls, param).value();
        const auto g = c.get(p, f, tools, *m.language, param);
        return g ? std::string() : g.error().message;
    };
    const Text bad(R"({"type": "object", "properties": {"when": {"type": "string", "format": "idn-email"}}})");
    AnswerFormat f, text;
    f.kind = AnswerFormat::Kind::json_schema;
    f.schema = &bad.root();
    f.strict = true;
    f.param = "text.format";
    std::string err = get(f, {}, ToolChoice::automatic);
    check(param == "text.format" && err.starts_with("text.format: #/properties/when/format"), "a format's keyword: " + err);
    f.strict = false;
    check(get(f, {}, ToolChoice::automatic).empty(), "the same without strict");
    const Text tools_text(R"([{"name": "a", "strict": true, "parameters": {"type": "object"}}, {"name": "b", "strict": true, "parameters":
        {"type": "object", "properties": {"x": {"type": "string", "format": "idn-email"}}}}])");
    std::vector<Tool> tools = tools_of(tools_text);
    err = get(text, tools, ToolChoice::automatic);
    check(param == "tools[1].function.parameters" && err.starts_with(param + ": #/properties/x/format"), "the tool at fault: " + err);
    err = get(text, tools, ToolChoice::required);
    check(param == "tools[1].function.parameters", "the tool at fault, required: " + err);
    err = get(f, tools, ToolChoice::automatic);
    check(param == "tools[1].function.parameters", "the tool at fault, beside a format: " + err);
    if (m.language->calls.name_stop()) {
        const std::string name = std::string("a") + m.language->calls.name_stop() + "b";
        const std::vector<Tool> odd = {{name, nullptr, true, "tools[0]"}};
        err = get(text, odd, ToolChoice::automatic);
        check(param == "tools" && err.starts_with("tools: tool " + name), "a name no call can hold: " + err);
    }
    // a refusal of the compiler is remembered
    const std::string text1 = "root ::= nothing\n";
    const auto r1 = c.compile(text1, m.language->vocabulary), r2 = c.compile(text1, m.language->vocabulary);
    check(!r1 && !r2 && r1.error().message == r2.error().message && c.stats().failures == 1 && c.stats().refusals_again == 1,
          "a text that does not compile: " + r1.error().message);
    // a schema within the writer's limits that is too much for the compiler
    std::string big = R"({"type": "object", "properties": {)";
    for (int i = 0; i < 12000; ++i) big += (i ? ", \"field" : "\"field") + std::to_string(i) + R"(": {"type": "string"})";
    const Text huge(big + "}}");
    f.schema = &huge.root();
    err = get(f, {}, ToolChoice::automatic);
    check(param == "text.format" && err.starts_with("text.format: "), "a schema that is too large: " + err);
}

// Whatever the interleaving, the compiler runs once: the others waited for it or came after it.
void test_single_flight(const TestModel& m) {
    constexpr size_t kThreads = 8;
    std::string text = "root ::= (";   // some milliseconds of compiling, which the others meet
    for (int i = 0; i < 3000; ++i) text += (i ? " | \"w" : " \"w") + std::to_string(i * 7919 % 100003) + "\"";
    text += " ) [a-z ]{0,300}\n";
    for (const bool refused : {false, true}) {
        Cache c;
        std::vector<Result<std::shared_ptr<const Grammar>>> got(kThreads);
        std::vector<Report> reports(kThreads);
        std::latch go(kThreads);
        std::vector<std::thread> threads;
        for (size_t i = 0; i < kThreads; ++i)
            threads.emplace_back([&, i] {
                go.arrive_and_wait();
                got[i] = c.compile(refused ? text + "extra ::= nothing\n" : text, m.language->vocabulary, &reports[i]);
            });
        for (std::thread& t : threads) t.join();
        const Cache::Stats s = c.stats();
        bool same = got[0].has_value() != refused;
        for (const auto& g : got)
            same = same && g.has_value() == !refused && (refused ? g.error().message == got[0].error().message : *g == *got[0]);
        check(same && s.compiles == 1 && s.failures == (refused ? 1u : 0u) && s.waits + s.hits + s.refusals_again == kThreads - 1,
              std::string("single flight") + (refused ? ", a refusal" : ""));
        std::printf("single flight: %zu threads, %llu compile, %llu waited, %llu came after it\n", kThreads,
                    static_cast<unsigned long long>(s.compiles), static_cast<unsigned long long>(s.waits),
                    static_cast<unsigned long long>(s.hits + s.refusals_again));
    }
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    const TestModel blocks(Form::blocks), bare(Form::bare), named(Form::named);
    test_format_fields();
    for (const TestModel* m : {&blocks, &bare, &named}) {
        test_plans(*m);
        test_shapes(*m);
        test_errors(*m);
    }
    test_lru();
    test_keys(blocks, named);
    test_single_flight(blocks);
    std::printf("%d checks, %d failed, %.1f s\n%s\n", g_checks, g_failed,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}
