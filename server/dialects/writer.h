// writer.h - the answer to a generating request in the form of the API the client speaks: chat completions, text
// completions, Anthropic Messages, OpenAI Responses. Each as server-sent events while the reply grows, or as one JSON
// body at the end. The code that runs a generation calls a Writer and knows nothing of the forms.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "sdk/api/kernel.h"
#include "sdk/json/json.h"
#include "server/dialects/translate.h"

namespace nibbler::dialects {

// How long reading and writing took, for the member `timings` (llama.cpp's names).
struct Timings {
    int64_t cached = 0;           // tokens of the prompt taken from the conversation cache
    int64_t read = 0;             // tokens of the prompt that were read
    double read_ms = 0;
    int64_t written = 0;          // tokens of the reply
    double write_ms = 0;
    // How many tokens were written in write_ms, for the speed; 0: there is no speed yet (0 is reported). Less than two
    // tokens make a delay, not a speed.
    int64_t rated = 0;
    int64_t drafted = -1;         // -1 while the reply runs: the drafts are left out
    int64_t drafts_kept = 0;
};
// {"cache_n", "prompt_n", "prompt_ms", ..., "draft_n", "draft_n_accepted"}
std::string timings_json(const Timings& timings);

// The end of a reply. The texts need to live only during the call that gets them.
struct End {
    std::string_view reason = "stop";     // OpenAI's finish_reason: stop, length, tool_calls
    std::string_view stop;                // the client's stop string that ended the answer; empty: none did
    int64_t prompt_tokens = 0;
    int64_t cached_tokens = 0;            // of these, taken from the conversation cache
    int64_t completion_tokens = 0;        // the thinking counted in
    int64_t reasoning_tokens = 0;
    int64_t prediction_tokens = 0;        // of the request's `prediction`; 0: it had none
    int64_t prediction_kept = 0;          // of these, how many are in the reply
    std::string_view timings;             // JSON text from timings_json(); empty: not known
};
// OpenAI's `usage` object: what the chat form (every Api but completions) and the text form carry, for the monitor too.
std::string usage_json(const End& end);

// A token and its probability before temperature and penalties.
struct TokenLogprob {
    std::string_view bytes;               // what the token stands for; not always whole characters
    float logprob = 0;
};

// One answer. Used by one thread at a time.
//
// The order of the calls: begin once; progress and prompt_read while and after the prompt is read; then text and calls
// as the reply brings them, a call being call_start, call_args*, call_end; at last one of finish, body and failed.
// For a streamed answer every method appends the bytes of its events to `out`, ready to be sent; the caller empties it.
// For an answer in one piece there is no begin and no finish: the same calls collect the reply, the caller throws away
// what they append, and body() gives the answer.
class Writer {
public:
    virtual ~Writer() = default;

    // The answer's id (chatcmpl-..., cmpl-..., msg_..., resp_...), also for the X-Request-Id header.
    virtual std::string_view id() const = 0;

    // The first events of a stream.
    virtual void begin(std::string& out) = 0;

    // How far the reading of the prompt is; events only for a client that asked with return_progress.
    virtual void progress(std::string& out, const Progress& progress) { (void)out, (void)progress; }
    // The first tokens of the reply are there, so the prompt is read: called once, before what they bring.
    virtual void prompt_read(std::string& out) { (void)out; }

    // The timings at this moment, for the events that follow (timings_per_token). Cheap: they are only kept.
    virtual void timings(const Timings& now) { (void)now; }
    // One token of the reply with its probability, and the most likely ones for its place (logprobs). It goes out with
    // the next piece of text or of a call. Not to be called for tokens that end the thinking or the reply, nor once a
    // stop string has ended the answer.
    virtual void token(const TokenLogprob& written, std::span<const TokenLogprob> best) { (void)written, (void)best; }

    // A piece of the thinking (`reasoning`) or of the answer: UTF-8, whole characters. An empty one does nothing.
    virtual void text(std::string& out, bool reasoning, std::string_view text) = 0;
    // A tool call begins. `call`: its index in the reply, from 0 up; `id`: from new_call_id().
    virtual void call_start(std::string& out, uint32_t call, std::string_view id, std::string_view name) = 0;
    // The next piece of its arguments as JSON.
    virtual void call_args(std::string& out, uint32_t call, std::string_view piece) = 0;
    // It is over. `complete`: false when the reply ended inside it. `arguments`: all of them as JSON. `raw`: the call as
    // the model wrote it, for an answer that cannot carry it as a call.
    virtual void call_end(std::string& out, uint32_t call, bool complete, std::string_view arguments,
                          std::string_view raw) = 0;

    // Nothing else came for a while: something for clients and proxies that give up on a silent connection.
    virtual void keepalive(std::string& out) = 0;

    // The last events of a stream.
    virtual void finish(std::string& out, const End& end) = 0;
    // The engine failed after the stream had begun: the last events.
    virtual void failed(std::string& out, std::string_view message) = 0;
    // The whole answer of a request without `stream`.
    virtual std::string body(const End& end) = 0;
};

// What an answer needs to know of its request. The texts and pointers are used only during make_writer().
struct Form {
    std::string_view model;                       // the name of the model that answers
    int64_t prompt_tokens = 0;                    // Messages report it at the start
    bool stream = false;
    // chat and text completions
    bool include_usage = false;                   // stream_options.include_usage: the counts as an event of their own
    bool return_progress = false;
    bool timings_per_token = false;
    bool logprobs = false;
    // Responses: the request as the client sent it, whose fields the answer repeats, and what its translation found
    const json::Value* request = nullptr;
    const ResponsesInfo* responses = nullptr;
};
std::unique_ptr<Writer> make_writer(Api api, const Form& form);

// call_ and 24 random digits.
std::string new_call_id();

// The body of an answer that is an error. `type`: "invalid_request_error", "server_error", ...; `param` and `code` as in
// Refusal. Responses always have all four members; the others leave out what is not given, except that `param` is null
// beside a `code`.
std::string error_body(Api api, std::string_view type, std::string_view message, std::string_view param = {},
                       std::string_view code = {});
// The same for a refused translation.
std::string error_body(Api api, const Refusal& refusal);

}  // namespace nibbler::dialects
