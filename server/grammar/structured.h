// structured.h - structured output, the part the routes use: what a request asks its reply to look like (an answer format,
// strict tools) becomes a plan, and the plan a compiled grammar that the request gives to the engine.
//
//     format = read_answer_format(request, "response_format", true)
//     plan   = make_plan(format, tools, choice, forced, parallel, thinking, language.calls, param)
//     cache.get(plan, format, tools, language, param)   -> Request::grammar, with plan.start and plan.trigger
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "sdk/api/kernel.h"
#include "sdk/json/json.h"
#include "server/grammar/gbnf.h"
#include "server/grammar/language.h"
#include "server/grammar/lru.h"
#include "server/grammar/tool_calls.h"

namespace nibbler::grammar {

// The form the answer must take.
struct AnswerFormat {
    enum class Kind : uint8_t { text, json_object, json_schema };
    Kind kind = Kind::text;
    const json::Value* schema = nullptr;   // points into the request; null: any JSON object
    bool strict = false;                   // schema keywords that are not supported are errors, not left out
    std::string param;                     // the field as the client named it: response_format, text.format, ...
    bool json() const { return kind != Kind::text; }
};

// Reads request["response_format"]: {"type": "json_schema", "json_schema": {name, schema, strict, description}}, the
// same with these fields beside "type", {"type": "json_object"} (with an optional "schema"), {"type": "text"}; no such
// field is text. `param` is what the client called the field, for errors; `strict_default` counts when the format does
// not say "strict". The result points into `request`.
Result<AnswerFormat> read_answer_format(const json::Value& request, std::string_view param, bool strict_default);

// The request's tool_choice.
enum class ToolChoice : uint8_t {
    automatic,   // the model decides
    none,        // no calls: the tools are not even shown to it
    required,    // at least one call
    named,       // exactly one call, of the tool `forced`
};

// What a grammar holds the reply to.
enum class Shape : uint8_t {
    none,              // nothing
    answer,            // one JSON value (a format without tools)
    answer_or_calls,   // one JSON value or tool calls (a format with tools the model may call)
    calls,             // tool calls only (tool_choice required or named, a strict tool among them)
    one_call,          // the body of each call the model opens itself (tool_choice automatic with a strict tool)
};
std::string_view shape_name(Shape s);   // for logs

struct Plan {
    Shape shape = Shape::none;
    std::vector<size_t> tools;            // the tools the call rules cover: places in the request's list
    int min_calls = 0, max_calls = -1;    // -1: no limit
    GrammarStart start = GrammarStart::reply;   // for Request::grammar_start
    int32_t trigger = -1;                       // for Request::grammar_trigger
};

// What the reply to a request may be. `forced`: the tool a named choice names. `parallel`: more than one call is
// allowed. `thinking`: the reply begins inside the thinking, so an answer begins after it. An error when the plan needs
// calls and no grammar can hold this model's; `param` is then the request's field that asks for it.
//
// Without a grammar (Shape::none) a tool_choice of required or named is still the caller's to see to.
Result<Plan> make_plan(const AnswerFormat& format, std::span<const Tool> tools, ToolChoice choice, std::string_view forced,
                       bool parallel, bool thinking, const CallSyntax& calls, std::string& param);

// The plan as grammar text (the dialect of README.md); empty for Shape::none. On an error `param` is the field at
// fault: the format's, a strict tool's, or "tools".
Result<std::string> grammar_text(const Plan& plan, const AnswerFormat& format, std::span<const Tool> tools,
                                 const Language& language, std::string& param);

// Everything that decides grammar_text's result, as one string: equal keys give equal texts. Empty when a value of the
// request cannot be printed; such a text is not kept.
std::string grammar_key(const Plan& plan, const AnswerFormat& format, std::span<const Tool> tools,
                        const Language& language);

// What Cache::get did, for a log line.
struct Report {
    bool text_hit = false;    // the grammar text was there
    double text_ms = 0;       // finding or writing it
    size_t text_bytes = 0;
    bool hit = false;         // the compiled grammar was there, or another request compiled it meanwhile
    double compile_ms = 0;    // without a hit
    CompileStats compile;     // without a hit
};

// Grammars for requests, kept: writing one takes up to some milliseconds and compiling one up to 1.5 s on every core,
// and clients send the same schemas and tools with every request. Kept are the texts by what they were written from, the
// compiled grammars by text, and the compiler's refusals by text, each the least recently used out first. A text is
// compiled once at a time: requests that need one being compiled wait for it and share the grammar or the refusal. One
// cache serves any number of models: the vocabulary is part of every key. Any thread.
class Cache {
public:
    // How many and how many bytes of each.
    struct Limits {
        size_t grammars = 64, grammar_bytes = size_t{256} << 20;
        size_t texts = 256, text_bytes = size_t{64} << 20;
        size_t refusals = 64, refusal_bytes = size_t{16} << 20;
    };
    Cache() : Cache(Limits()) {}
    explicit Cache(const Limits& limits)
        : grammars_(limits.grammars, limits.grammar_bytes), texts_(limits.texts, limits.text_bytes),
          refusals_(limits.refusals, limits.refusal_bytes) {}

    // The grammar of a plan; null for Shape::none. The error is a sentence for the client that begins with the field it
    // is about, which is also in `param`. A grammar in use stays alive when the cache lets it go.
    Result<std::shared_ptr<const Grammar>> get(const Plan& plan, const AnswerFormat& format, std::span<const Tool> tools,
                                               const Language& language, std::string& param, Report* report = nullptr);

    // The same for a grammar text of any origin, with the compiler's own message on an error.
    Result<std::shared_ptr<const Grammar>> compile(const std::string& text,
                                                   const std::shared_ptr<const Vocabulary>& vocabulary,
                                                   Report* report = nullptr);

    struct Stats {
        size_t grammars = 0, bytes = 0;                  // held now
        uint64_t hits = 0, misses = 0, evictions = 0;
        uint64_t compiles = 0, failures = 0;             // run, and how many of them refused
        uint64_t refusals_again = 0;                     // refused from memory, not compiled again
        uint64_t waits = 0;                              // requests that waited for another's compile
        double compile_ms = 0;                           // of all compiles
        size_t texts = 0, text_bytes = 0;                // held now
        uint64_t text_hits = 0, text_misses = 0, text_evictions = 0;
    };
    Stats stats() const;

private:
    // A compile that runs; the others who need its text wait on `ended` until `done`.
    struct Flight {
        std::condition_variable ended;
        bool done = false;
        Result<std::shared_ptr<const Grammar>> result;
    };
    Result<std::shared_ptr<const std::string>> text_of(const Plan& plan, const AnswerFormat& format,
                                                       std::span<const Tool> tools, const Language& language,
                                                       std::string& param, bool& hit);

    mutable std::mutex mutex_;   // guards everything below
    std::unordered_map<std::string, std::shared_ptr<Flight>> flights_;
    Lru<const Grammar> grammars_;
    Lru<const std::string> texts_;
    Lru<const std::string> refusals_;   // the messages
    Stats stats_;                       // the counters; what is held now comes from the maps
};

}  // namespace nibbler::grammar
