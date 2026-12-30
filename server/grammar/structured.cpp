// structured.cpp - structured output (structured.h): reading the format, choosing what a grammar holds the reply to,
// writing it with json_schema.h and tool_calls.h, and keeping what was compiled.
#include "server/grammar/structured.h"

#include <algorithm>
#include <format>
#include <numeric>

#include "server/base/base.h"
#include "server/grammar/json_schema.h"

namespace nibbler::grammar {

namespace {

// White space around and between answers and calls. Bounded: with no end to it a model can write blank lines until its
// token limit.
constexpr std::string_view kWhite = "root-ws ::= [ \\t\\n]{0,16}\n";

std::string brief(const json::Value& v) {
    std::string s;
    json::dump(v, s, {.ensure_ascii = false});
    if (s.size() > 80) s = s.substr(0, 77) + "...";
    return s;
}

std::vector<Tool> covered(std::span<const Tool> tools, const Plan& plan) {
    std::vector<Tool> some;
    some.reserve(plan.tools.size());
    for (const size_t i : plan.tools) some.push_back(tools[i]);
    return some;
}

// The writers report one error for the whole set of tools: when a strict tool's schema fails by itself, that tool is to
// blame, with the message of its own schema.
Error blame_tool(std::span<const Tool> tools, Error error, std::string& param) {
    for (const Tool& t : tools) {
        if (!t.strict || !t.parameters) continue;
        std::string scratch;
        if (Result<> alone = schema_rules(*t.parameters, "t", {.strict = true}, scratch); !alone) {
            param = t.param;
            return std::move(alone.error());
        }
    }
    param = "tools";
    return error;
}

}  // namespace

Result<AnswerFormat> read_answer_format(const json::Value& request, std::string_view param, bool strict_default) {
    AnswerFormat out;
    out.param = param;
    const json::Value* rf = request.find("response_format");
    if (!rf || rf->is_null()) return out;
    if (!rf->is_object())
        return fail("{}: expected an object such as {{\"type\": \"json_object\"}}, not {}", param, brief(*rf));
    const json::Value& type = (*rf)["type"];
    const std::string_view kind = type.as_string();
    if (type.is_null() || kind == "text") return out;
    if (kind == "json_object") {
        out.kind = AnswerFormat::Kind::json_object;
        out.strict = strict_default;
        if (const json::Value* s = rf->find("schema"); s && !s->is_null()) {   // llama.cpp's clients send one here
            if (!s->is_object()) return fail("{}.schema: expected a JSON schema object, not {}", param, brief(*s));
            out.schema = s;
        }
        return out;
    }
    if (kind != "json_schema")
        return fail("{}.type: expected text, json_object or json_schema, not {}", param, brief(type));
    out.kind = AnswerFormat::Kind::json_schema;
    // chat completions nest the fields in "json_schema"; the Responses and Messages APIs put them beside "type"
    const json::Value* box = rf;
    std::string at(param);
    if (const json::Value* js = rf->find("json_schema"); js && !js->is_null()) {
        if (!js->is_object())
            return fail("{}.json_schema: expected an object with name and schema, not {}", param, brief(*js));
        box = js;
        at += ".json_schema";
    }
    for (std::string_view k : {std::string_view("name"), std::string_view("description")}) {
        const json::Value* v = box->find(k);
        if (v && !v->is_null() && !v->is_string()) return fail("{}.{}: expected a string, not {}", at, k, brief(*v));
    }
    const json::Value* strict = box->find("strict");
    if (strict && !strict->is_null() && !strict->is_bool())
        return fail("{}.strict: expected a boolean, not {}", at, brief(*strict));
    out.strict = strict && strict->is_bool() ? strict->as_bool() : strict_default;
    const json::Value* schema = box->find("schema");
    if (!schema || schema->is_null()) return fail("{}.schema: send the JSON schema the answer must follow", at);
    if (!schema->is_object()) return fail("{}.schema: expected a JSON schema object, not {}", at, brief(*schema));
    out.schema = schema;
    return out;
}

std::string_view shape_name(Shape s) {
    switch (s) {
        case Shape::answer: return "answer";
        case Shape::answer_or_calls: return "answer or calls";
        case Shape::calls: return "calls";
        case Shape::one_call: return "strict call";
        default: return "none";
    }
}

Result<Plan> make_plan(const AnswerFormat& format, std::span<const Tool> tools, ToolChoice choice, std::string_view forced,
                       bool parallel, bool thinking, const CallSyntax& calls, std::string& param) {
    Plan p;
    const GrammarStart answer = thinking ? GrammarStart::after_thinking : GrammarStart::reply;
    if (choice == ToolChoice::none) tools = {};
    std::vector<size_t> all(tools.size());
    std::iota(all.begin(), all.end(), size_t{0});
    const auto strict = [&](size_t i) { return tools[i].strict; };
    if (choice == ToolChoice::required || choice == ToolChoice::named) {
        // The answer is calls, so the format does not apply. Without a strict tool among those that may be called there
        // is no schema to hold them to.
        if (choice == ToolChoice::named) std::erase_if(all, [&](size_t i) { return tools[i].name != forced; });
        if (std::none_of(all.begin(), all.end(), strict)) return p;
        p.shape = Shape::calls;
        p.tools = std::move(all);
        p.min_calls = 1;
        p.max_calls = parallel && choice == ToolChoice::required ? -1 : 1;   // a named choice is one call
        p.start = answer;
    } else if (format.json()) {
        p.shape = tools.empty() ? Shape::answer : Shape::answer_or_calls;
        p.tools = std::move(all);
        p.max_calls = parallel ? -1 : 1;
        p.start = answer;
    } else if (std::any_of(all.begin(), all.end(), strict)) {
        p.shape = Shape::one_call;   // free text; each call the model opens is held from its opening token on
        p.tools = std::move(all);
        p.max_calls = parallel ? -1 : 1;
        p.start = GrammarStart::trigger;
        p.trigger = calls.open;
    }
    if (p.shape != Shape::none && p.shape != Shape::answer && !calls.problem.empty()) {
        const auto at = std::find_if(p.tools.begin(), p.tools.end(), strict);
        param = at != p.tools.end() ? tools[*at].param : format.param;
        return fail("{}: {}", param, calls.problem);
    }
    return p;
}

Result<std::string> grammar_text(const Plan& plan, const AnswerFormat& format, std::span<const Tool> tools,
                                 const Language& language, std::string& param) {
    std::string gbnf;
    if (plan.shape == Shape::none) return gbnf;
    const SchemaOptions options{.strict = format.strict};
    if (plan.shape == Shape::answer) {
        if (Result<> r = response_format_gbnf(format.schema, options, language.end, gbnf); !r) {
            param = format.param;
            return std::unexpected(std::move(r.error()));
        }
        return gbnf;
    }
    const std::vector<Tool> some = covered(tools, plan);
    Result<> written;
    if (plan.shape == Shape::calls) {
        written = tool_choice_gbnf(some, plan.min_calls, plan.max_calls, language.calls, language.end, gbnf);
    } else if (plan.shape == Shape::one_call) {
        // With one call allowed its grammar goes on to the end of the reply, so the first call is the last.
        const bool last = plan.max_calls == 1;
        if (last) gbnf = std::format("root ::= call root-ws <[{}]>\n{}", language.end, kWhite);
        written = tool_call_rules(some, last ? "call" : "root", language.calls, gbnf);
    } else {
        // The JSON answer or a run of calls, never both. The writers' helper rules begin with "answer-" and "call-".
        gbnf = std::format("root ::= root-ws ( {} ) {}<[{}]>\nroot-call ::= <[{}]> call\n{}",
                           plan.max_calls == 1 ? "answer | root-call" : "answer root-ws | root-call ( root-ws root-call )*",
                           plan.max_calls == 1 ? "root-ws " : "", language.end, language.calls.open, kWhite);
        if (!format.schema) {
            any_json_rules("answer", true, gbnf);
        } else if (Result<> r = schema_rules(*format.schema, "answer", options, gbnf); !r) {
            param = format.param;
            return std::unexpected(std::move(r.error()));
        }
        written = tool_call_rules(some, "call", language.calls, gbnf);
    }
    if (!written) return std::unexpected(blame_tool(some, std::move(written.error()), param));
    return gbnf;
}

std::string grammar_key(const Plan& plan, const AnswerFormat& format, std::span<const Tool> tools,
                        const Language& language) {
    std::string k = std::format("{} {} {}", static_cast<int>(plan.shape), plan.min_calls, plan.max_calls);
    const json::DumpOptions compact{.ensure_ascii = false, .item_separator = ",", .key_separator = ":"};
    bool ok = true;
    const auto value = [&](const json::Value* v) {   // a JSON value is its own delimiter
        k += ' ';
        if (!v) k += "null";
        else ok = ok && json::dump(*v, k, compact) == json::Errc::ok;
    };
    if (plan.shape == Shape::answer || plan.shape == Shape::answer_or_calls) {
        k += format.kind == AnswerFormat::Kind::json_schema ? " schema" : " object";
        k += format.strict ? " strict" : " loose";
        value(format.schema);
    }
    if (plan.shape != Shape::answer)
        for (const size_t i : plan.tools) {
            const json::Value name = json::Value::string(tools[i].name);
            value(&name);
            k += tools[i].strict ? " strict" : " free";
            value(tools[i].parameters);
        }
    if (!ok) return {};
    return std::format("{}\n{}", language.key, k);
}

Result<std::shared_ptr<const std::string>> Cache::text_of(const Plan& plan, const AnswerFormat& format,
                                                          std::span<const Tool> tools, const Language& language,
                                                          std::string& param, bool& hit) {
    const std::string key = grammar_key(plan, format, tools, language);
    if (!key.empty()) {
        std::lock_guard lock(mutex_);
        std::shared_ptr<const std::string> found = texts_.find(key);
        ++(found ? stats_.text_hits : stats_.text_misses);
        if (found) {
            hit = true;
            return found;
        }
    }
    Result<std::string> written = grammar_text(plan, format, tools, language, param);
    if (!written) return std::unexpected(std::move(written.error()));
    auto text = std::make_shared<const std::string>(std::move(*written));
    if (!key.empty()) {
        std::lock_guard lock(mutex_);
        texts_.insert(key, text, text->size());
    }
    return text;
}

Result<std::shared_ptr<const Grammar>> Cache::get(const Plan& plan, const AnswerFormat& format,
                                                  std::span<const Tool> tools, const Language& language,
                                                  std::string& param, Report* report) {
    if (plan.shape == Shape::none) return nullptr;
    Report r;
    const double start = mono_ms();
    Result<std::shared_ptr<const std::string>> text = text_of(plan, format, tools, language, param, r.text_hit);
    if (!text) return fail_with(param, text.error());
    r.text_ms = mono_ms() - start;
    r.text_bytes = (*text)->size();
    Result<std::shared_ptr<const Grammar>> grammar = compile(**text, language.vocabulary, &r);
    if (report) *report = r;
    if (!grammar) {
        param = plan.shape == Shape::calls || plan.shape == Shape::one_call ? "tools" : format.param;
        return fail_with(param + ": its grammar did not compile", grammar.error());
    }
    return grammar;
}

Result<std::shared_ptr<const Grammar>> Cache::compile(const std::string& text,
                                                      const std::shared_ptr<const Vocabulary>& vocabulary, Report* report) {
    const std::string key = std::format("{:016x}\n{}", vocabulary->fingerprint(), text);
    std::shared_ptr<Flight> mine;
    {
        std::unique_lock lock(mutex_);
        if (std::shared_ptr<const Grammar> found = grammars_.find(key)) {
            ++stats_.hits;
            if (report) report->hit = true;
            return found;
        }
        ++stats_.misses;
        if (const std::shared_ptr<const std::string> message = refusals_.find(key)) {
            ++stats_.refusals_again;
            return fail("{}", *message);
        }
        if (const auto it = flights_.find(key); it != flights_.end()) {
            const std::shared_ptr<Flight> other = it->second;
            ++stats_.waits;
            other->ended.wait(lock, [&] { return other->done; });
            if (report) report->hit = true;
            return other->result;
        }
        mine = std::make_shared<Flight>();
        flights_.emplace(key, mine);
    }
    CompileStats figures;
    Result<std::shared_ptr<const Grammar>> result = compile_gbnf(text, vocabulary, &figures);
    {
        std::lock_guard lock(mutex_);
        ++stats_.compiles;
        stats_.compile_ms += figures.ms;
        if (result) {
            grammars_.insert(key, *result, figures.bytes);
        } else {
            ++stats_.failures;
            // a refusal by the time limit alone (a busy machine) is not the text's fault: the next request tries again
            if (!figures.timed_out)
                refusals_.insert(key, std::make_shared<const std::string>(result.error().message),
                                 result.error().message.size());
        }
        mine->result = result;
        mine->done = true;
        flights_.erase(key);
    }
    mine->ended.notify_all();
    if (report) {
        report->compile_ms = figures.ms;
        report->compile = figures;
    }
    return result;
}

Cache::Stats Cache::stats() const {
    std::lock_guard lock(mutex_);
    Stats s = stats_;
    s.grammars = grammars_.count();
    s.bytes = grammars_.bytes();
    s.evictions = grammars_.evictions();
    s.texts = texts_.count();
    s.text_bytes = texts_.bytes();
    s.text_evictions = texts_.evictions();
    return s;
}

}  // namespace nibbler::grammar
