// writer_tests.cpp - the answers of all four APIs (server/dialects/writer.h): the exact events of a stream and the
// exact body for replies of every kind, the probabilities, progress and timings, and the bodies of errors. Ids and
// times are replaced by numbers first, after their form is checked.
#include "server/dialects/writer.h"

#include <functional>
#include <map>

#include "tests/dialects/check.h"

using namespace nibbler;
using namespace nibbler::dialects;
using namespace nibbler::test;

namespace {

bool hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }
bool digit(char c) { return c >= '0' && c <= '9'; }

// Random ids become <1>, <2>... in the order of their first appearance, times become T.
std::string settled(std::string_view text) {
    std::string s;
    std::map<std::string, int, std::less<>> seen;
    for (size_t i = 0; i < text.size();) {
        if (i > 0 && (text[i - 1] == '_' || text[i - 1] == '-') && hex(text[i])) {
            size_t end = i;
            while (end < text.size() && hex(text[end])) ++end;
            if (end - i == 24 || end - i == 32) {
                const std::string id(text.substr(i, end - i));
                const int number = seen.try_emplace(id, static_cast<int>(seen.size()) + 1).first->second;
                s += (id.size() == 24 ? "<" : "<<") + std::to_string(number) + (id.size() == 24 ? ">" : ">>");
                i = end;
                continue;
            }
        }
        s += text[i++];
        for (const std::string_view name : {"\"created\":", "\"created_at\":", "\"completed_at\":"}) {
            if (!s.ends_with(name)) continue;
            size_t end = i;
            while (end < text.size() && digit(text[end])) ++end;
            if (end - i == 10) s += 'T', i = end;
        }
    }
    return s;
}

// The events of a stream, each on a line: what stands behind "data: ". An event with a name must have it in its data too.
std::string events(std::string_view stream) {
    const std::string_view all = stream;
    std::string s;
    bool framed = all.empty() || all.ends_with("\n\n");
    for (size_t at = 0; at < all.size();) {
        const size_t end = all.find("\n\n", at);
        if (end == all.npos) break;
        std::string_view event = all.substr(at, end - at);
        at = end + 2;
        if (event.starts_with("event: ")) {
            const size_t line = event.find("\ndata: ");
            if (line == event.npos) { framed = false; continue; }
            const std::string_view name = event.substr(7, line - 7);
            event.remove_prefix(line + 7);
            framed = framed && event.starts_with("{\"type\":\"" + std::string(name) + "\"");
        } else if (event.starts_with("data: ")) {
            event.remove_prefix(6);
        } else {
            framed = framed && event.starts_with(":");
        }
        framed = framed && event.find('\n') == event.npos;
        if (!event.starts_with(":") && event != "[DONE]") framed = framed && json::Document().parse(event);
        s += event;
        s += '\n';
    }
    check(framed, "every event is framed and its data is JSON");
    return settled(s);
}

using Reply = std::function<void(Writer&, std::string&)>;

std::string stream(Api api, Form form, const Reply& reply, const End& end) {
    form.stream = true;
    const auto w = make_writer(api, form);
    std::string out;
    w->begin(out);
    reply(*w, out);
    w->finish(out, end);
    check(out.find(w->id()) != out.npos, "the events carry the answer's id");
    return events(out);
}

std::string body(Api api, Form form, const Reply& reply, const End& end) {
    form.stream = false;
    const auto w = make_writer(api, form);
    std::string ignored;
    reply(*w, ignored);
    const std::string s = w->body(end);
    check(json::Document().parse(s), "a body is JSON");
    check(s.find(w->id()) != s.npos, "the body carries the answer's id");
    return settled(s);
}

// Thinking, an answer and two calls, in pieces.
void whole_reply(Writer& w, std::string& out) {
    w.text(out, true, "Let ");
    w.text(out, true, "me.");
    w.text(out, false, "");
    w.text(out, false, "\"Hi\"\n");
    w.text(out, false, "ü");
    w.call_start(out, 0, "call_a", "get");
    w.call_args(out, 0, "{\"p\":");
    w.call_args(out, 0, "\"x\"}");
    w.call_end(out, 0, true, "{\"p\":\"x\"}", "<raw>");
    w.call_start(out, 1, "call_b", "now");
    w.call_args(out, 1, "{}");
    w.call_end(out, 1, true, "{}", "<raw>");
}
constexpr End kWholeEnd{.reason = "tool_calls", .prompt_tokens = 10, .cached_tokens = 4, .completion_tokens = 7, .reasoning_tokens = 2};

void answer_only(Writer& w, std::string& out) { w.text(out, false, "Hi"); }
void nothing(Writer&, std::string&) {}

// ---- chat completions -----------------------------------------------------------------------------------------------

// Every event of a chat stream begins with this.
const std::string kChat = R"({"id":"chatcmpl-<1>","object":"chat.completion.chunk","created":T,"model":"m","choices":[)";
std::string chat_piece(std::string_view delta, std::string_view behind = "") {
    return kChat + R"({"index":0,"delta":)" + std::string(delta) + R"(,"finish_reason":null)" + std::string(behind) + "}]}\n";
}
const std::string kChatBegin = chat_piece(R"({"role":"assistant","content":""})");
const std::string kChatUsage = R"("usage":{"prompt_tokens":10,"completion_tokens":7,"total_tokens":17,"prompt_tokens_details":{"cached_tokens":4},)"
                               R"("completion_tokens_details":{"reasoning_tokens":2}})";
const std::string kDone = "[DONE]\n";

void chat() {
    const Form form{.model = "m"};
    expect(stream(Api::chat, form, whole_reply, kWholeEnd),
           kChatBegin + chat_piece(R"({"reasoning_content":"Let "})") + chat_piece(R"({"reasoning_content":"me."})") +
               chat_piece(R"({"content":"\"Hi\"\n"})") + chat_piece(R"({"content":"ü"})") +
               chat_piece(R"({"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"get","arguments":""}}]})") +
               chat_piece(R"({"tool_calls":[{"index":0,"function":{"arguments":"{\"p\":"}}]})") +
               chat_piece(R"({"tool_calls":[{"index":0,"function":{"arguments":"\"x\"}"}}]})") +
               chat_piece(R"({"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"now","arguments":""}}]})") +
               chat_piece(R"({"tool_calls":[{"index":1,"function":{"arguments":"{}"}}]})") + kChat +
               R"({"index":0,"delta":{},"finish_reason":"tool_calls"}],)" + kChatUsage + "}\n" + kDone,
           "chat: a stream with everything");
    expect(body(Api::chat, form, whole_reply, kWholeEnd),
           R"({"id":"chatcmpl-<1>","object":"chat.completion","created":T,"model":"m","choices":[{"index":0,"message":{"role":"assistant",)"
           R"("content":"\"Hi\"\nü","reasoning_content":"Let me.","tool_calls":[)"
           R"({"id":"call_a","type":"function","function":{"name":"get","arguments":"{\"p\":\"x\"}"}},)"
           R"({"id":"call_b","type":"function","function":{"name":"now","arguments":"{}"}}]},"finish_reason":"tool_calls"}],)" +
               kChatUsage + "}",
           "chat: a body with everything");

    // An empty reply, with the counts as an event of their own and the timings of the end.
    const std::string empty_usage =
        R"("usage":{"prompt_tokens":3,"completion_tokens":0,"total_tokens":3,"prompt_tokens_details":{"cached_tokens":0}})";
    const End short_end{.prompt_tokens = 3, .timings = R"({"cache_n":0})"};
    Form apart = form;
    apart.include_usage = true;
    expect(stream(Api::chat, apart, nothing, short_end),
           kChatBegin + kChat + R"({"index":0,"delta":{},"finish_reason":"stop"}],"usage":null,"timings":{"cache_n":0}})" + "\n" +
               kChat + "]," + empty_usage + "}\n" + kDone,
           "chat: include_usage");
    expect(body(Api::chat, form, nothing, short_end),
           R"({"id":"chatcmpl-<1>","object":"chat.completion","created":T,"model":"m","choices":[{"index":0,)"
           R"("message":{"role":"assistant","content":null},"finish_reason":"stop"}],)" + empty_usage + R"(,"timings":{"cache_n":0}})",
           "chat: an empty reply");

    // The reply ends inside a call: the stream has told of it, a body leaves it out.
    const Reply half = [](Writer& w, std::string& out) {
        w.call_start(out, 0, "call_a", "get");
        w.call_args(out, 0, "{\"p");
        w.call_end(out, 0, false, "{\"p", "raw");
    };
    const std::string s = body(Api::chat, form, half, {.reason = "length"});
    check(s.find("tool_calls") == s.npos && s.find(R"("content":null)") != s.npos && s.find(R"("finish_reason":"length")") != s.npos,
          "chat: half a call is no call");
}

// ---- text completions -----------------------------------------------------------------------------------------------

const std::string kText = R"({"id":"cmpl-<1>","object":"text_completion.chunk","created":T,"model":"m","choices":[)";

void completions() {
    const Form form{.model = "m"};
    const Reply reply = [](Writer& w, std::string& out) {
        w.text(out, false, "a\"");
        w.text(out, true, "b");   // a text completion knows no thinking
    };
    const End end{.reason = "length", .prompt_tokens = 2, .cached_tokens = 1, .completion_tokens = 5};
    const std::string usage = 
        R"("usage":{"prompt_tokens":2,"completion_tokens":5,"total_tokens":7,"prompt_tokens_details":{"cached_tokens":1}}})";
    expect(stream(Api::completions, form, reply, end),
           kText + R"({"index":0,"text":"a\"","finish_reason":null}]})" + "\n" + kText +
               R"({"index":0,"text":"b","finish_reason":null}]})" + "\n" + kText +
               R"({"index":0,"text":"","finish_reason":"length","stop_reason":null}],)" + usage + "\n" + kDone,
           "completions: a stream");
    expect(body(Api::completions, form, reply, end),
           R"({"id":"cmpl-<1>","object":"text_completion","created":T,"model":"m","choices":[{"index":0,"text":"a\"b",)"
           R"("finish_reason":"length","stop_reason":null}],)" + usage,
           "completions: a body");
    const std::string timed = body(Api::completions, form, reply, {.timings = R"({"predicted_n":5})"});
    check(timed.ends_with(R"(,"timings":{"predicted_n":5}})"), "completions: the timings");
}

// ---- probabilities, progress, timings ------------------------------------------------------------------------------

std::string entry(std::string_view token, std::string_view logprob, std::string_view bytes, std::string_view best = "") {
    return R"({"token":")" + std::string(token) + R"(","logprob":)" + std::string(logprob) + R"(,"bytes":[)" + std::string(bytes) +
           R"(],"top_logprobs":[)" + std::string(best) + "]}";
}

void probabilities() {
    const Reply reply = [](Writer& w, std::string& out) {
        const auto token = [&](std::string_view bytes, float logprob) { w.token({bytes, logprob}, {}); };
        token("t", -0.25f);
        w.text(out, true, "t");
        const TokenLogprob best[] = {{"\xC3", -0.5f}, {"b", -1.5f}};
        w.token({"\xC3", -0.5f}, best);   // half a character: nothing to show yet
        token("\xBC", 0.0f);
        w.text(out, false, "ü");
        w.text(out, false, "!");   // held back before, no token of its own
        token("c", -1.0f);
        w.call_start(out, 0, "call_a", "get");
        token("{}", -0.1234567f);
        w.call_args(out, 0, "{}");
        token("/c", -2.0f);
        w.call_end(out, 0, true, "{}", "raw");
    };
    Form form{.model = "m", .logprobs = true};
    const End end{.reason = "tool_calls"};
    const std::string t = entry("t", "-0.25", "116"), c = entry("c", "-1.0", "99"), args = entry("{}", "-0.123457", "123,125"),
                      tail = entry("/c", "-2.0", "47,99"),
                      u = entry("\xEF\xBF\xBD", "-0.5", "195",
                                "{\"token\":\"\xEF\xBF\xBD\",\"logprob\":-0.5,\"bytes\":[195]},{\"token\":\"b\",\"logprob\":-1.5,\"bytes\":[98]}") +
                          "," + entry("\xEF\xBF\xBD", "0.0", "188");
    const auto call = [](const std::string& entries) {
        return R"(,"logprobs":{"content":[],"tool_calls":[{"index":0,"content":[)" + entries + "]}]}";
    };
    expect(stream(Api::chat, form, reply, end),
           kChatBegin + chat_piece(R"({"reasoning_content":"t"})", R"(,"logprobs":{"content":[],"reasoning_content":[)" + t + "]}") +
               chat_piece(R"({"content":"ü"})", R"(,"logprobs":{"content":[)" + u + "]}") + chat_piece(R"({"content":"!"})") +
               chat_piece(R"({"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"get","arguments":""}}]})", call(c)) +
               chat_piece(R"({"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]})", call(args)) + kChat +
               R"({"index":0,"delta":{},"finish_reason":"tool_calls")" + call(tail) +
               R"(}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0,"prompt_tokens_details":{"cached_tokens":0}}})" +
               "\n" + kDone,
           "probabilities go out with the piece their tokens brought");
    const std::string whole = body(Api::chat, form, reply, end);
    const std::string want = R"("finish_reason":"tool_calls","logprobs":{"content":[)" + u + R"(],"reasoning_content":[)" + t +
                             R"(],"tool_calls":[{"index":0,"content":[)" + c + "," + args + "," + tail + "]}]}}]";
    check(whole.find(want) != whole.npos, "a body has them by part");

    // The last tokens bring no text: they go with the end.
    const Reply answer = [](Writer& w, std::string& out) {
        w.token({"a", -1.0f}, {});
        w.text(out, false, "a");
        w.token({"b", -2.0f}, {});
    };
    const std::string text = body(Api::completions, form, answer, {});
    check(text.find(R"("stop_reason":null,"logprobs":{"content":[)" + entry("a", "-1.0", "97") + "," + entry("b", "-2.0", "98") + "]}}]") !=
              text.npos,
          "a text completion has one list");
    const std::string ended = stream(Api::chat, form, answer, {});
    check(ended.find(R"("delta":{},"finish_reason":"stop","logprobs":{"content":[)" + entry("b", "-2.0", "98") + "]}}]") != ended.npos,
          "tokens without text go with the last event");
    const std::string none = stream(Api::chat, form, answer_only, {});
    check(none.find(R"("delta":{},"finish_reason":"stop","logprobs":{"content":[]}}])") != none.npos, "an empty list when none wait");

    form.logprobs = false;
    for (const std::string& s : {stream(Api::chat, form, reply, end), body(Api::chat, form, reply, end), body(Api::messages, form, reply, end),
                                 stream(Api::messages, form, reply, end)})
        check(s.find("logprob") == s.npos, "nobody asked for them");
}

void progress_and_timings() {
    const auto progress = [](std::string_view head, int processed, int ms) {
        return std::string(head) + R"({"index":0,"delta":{"role":"assistant","content":null},"finish_reason":null}],"prompt_progress":{)"
               R"("total":100,"cache":20,"processed":)" + std::to_string(processed) + R"(,"time_ms":)" + std::to_string(ms) + "}}\n";
    };
    const std::string end = R"({"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,)"
                            R"("total_tokens":0,"prompt_tokens_details":{"cached_tokens":0}}})";
    const Reply reads = [](Writer& w, std::string& out) {
        w.progress(out, {.total = 100, .cached = 20, .processed = 20, .ms = 0});
        w.progress(out, {.total = 100, .cached = 20, .processed = 60, .ms = 12.9});
        w.prompt_read(out);
    };
    const Reply reads_all = [&](Writer& w, std::string& out) {
        w.progress(out, {.total = 100, .cached = 20, .processed = 100, .ms = 12.9});
        w.prompt_read(out);
    };
    Form form{.model = "m", .return_progress = true};
    expect(stream(Api::chat, form, reads, {}),
           kChatBegin + progress(kChat, 20, 0) + progress(kChat, 60, 12) + progress(kChat, 100, 12) + kChat + end + "\n" + kDone,
           "progress, and the whole prompt at the end");
    expect(stream(Api::chat, form, reads_all, {}), kChatBegin + progress(kChat, 100, 12) + kChat + end + "\n" + kDone,
           "the last report is not repeated");
    expect(stream(Api::chat, form, [](Writer& w, std::string& out) { w.prompt_read(out); }, {}), kChatBegin + kChat + end + "\n" + kDone,
           "no report, no last report");
    check(stream(Api::completions, form, reads, {}).starts_with(progress(kText, 20, 0)), "a text completion reports in the same form");
    form.return_progress = false;
    expect(stream(Api::chat, form, reads, {}), kChatBegin + kChat + end + "\n" + kDone, "only when asked for");
    for (const Api api : {Api::messages, Api::responses}) {
        const auto w = make_writer(api, {.model = "m", .stream = true, .return_progress = true});
        std::string out;
        reads(*w, out);
        check(out.empty(), "the other two APIs have no progress");
    }

    const Timings now{.cached = 20, .read = 80, .read_ms = 40.06, .written = 5, .write_ms = 20.06, .rated = 4};
    const std::string shown = R"({"cache_n":20,"prompt_n":80,"prompt_ms":40.1,"prompt_per_token_ms":0.501,"prompt_per_second":1997.0,)"
                              R"("predicted_n":5,"predicted_ms":20.1,"predicted_per_token_ms":5.015,"predicted_per_second":199.4)";
    expect(timings_json(now), shown + "}", "timings while the reply runs");
    Timings last = now;
    last.drafted = 9, last.drafts_kept = 3;
    expect(timings_json(last), shown + R"(,"draft_n":9,"draft_n_accepted":3})", "timings at the end");
    expect(timings_json({}), R"({"cache_n":0,"prompt_n":0,"prompt_ms":0.0,"prompt_per_token_ms":0.0,"prompt_per_second":0.0,)"
                             R"("predicted_n":0,"predicted_ms":0.0,"predicted_per_token_ms":0.0,"predicted_per_second":0.0})",
           "nothing measured divides nothing");
    const Reply timed = [&](Writer& w, std::string& out) {
        w.timings({});
        w.text(out, false, "a");   // no token yet
        w.timings(now);
        w.text(out, false, "b");
    };
    form.timings_per_token = true;
    expect(stream(Api::chat, form, timed, {}),
           kChatBegin + chat_piece(R"({"content":"a"})") + kChat + R"({"index":0,"delta":{"content":"b"},"finish_reason":null}],"timings":)" +
               shown + "}}\n" + kChat + end + "\n" + kDone,
           "timings beside every piece");
    form.timings_per_token = false;
    check(stream(Api::chat, form, timed, {}).find("timings") == std::string::npos, "only when asked for");
}

void usage() {
    End end{.prompt_tokens = 5, .cached_tokens = 2, .completion_tokens = 3, .prediction_tokens = 10, .prediction_kept = 4};
    expect(usage_json(end),
           R"({"prompt_tokens":5,"completion_tokens":3,"total_tokens":8,"prompt_tokens_details":{"cached_tokens":2},)"
           R"("completion_tokens_details":{"accepted_prediction_tokens":4,"rejected_prediction_tokens":6}})", "usage with a prediction");
    end.prediction_kept = 11;
    check(usage_json(end).find(R"("accepted_prediction_tokens":10,"rejected_prediction_tokens":0)") != std::string::npos,
          "never more kept than there were");
    end.prediction_tokens = 0;
    expect(usage_json(end), R"({"prompt_tokens":5,"completion_tokens":3,"total_tokens":8,"prompt_tokens_details":{"cached_tokens":2}})",
           "usage of a text completion");
}

// ---- Messages ------------------------------------------------------------------------------------------------------

const std::string kMessage = R"("id":"msg_<1>","type":"message","role":"assistant","model":"m","content":[)";

void messages() {
    const Form form{.model = "m", .prompt_tokens = 10};
    const std::string begin = R"({"type":"message_start","message":{)" + kMessage +
                              R"(],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":0}}})" + "\n";
    const auto start = [](int i, std::string_view block) {
        return R"({"type":"content_block_start","index":)" + std::to_string(i) + R"(,"content_block":)" + std::string(block) + "}\n";
    };
    const auto delta = [](int i, std::string_view d) {
        return R"({"type":"content_block_delta","index":)" + std::to_string(i) + R"(,"delta":)" + std::string(d) + "}\n";
    };
    const auto stop = [](int i) { return R"({"type":"content_block_stop","index":)" + std::to_string(i) + "}\n"; };
    const auto end = [](std::string_view reason, std::string_view sequence, std::string_view usage, std::string_view timings = "") {
        return R"({"type":"message_delta","delta":{"stop_reason":")" + std::string(reason) + R"(","stop_sequence":)" + std::string(sequence) +
               R"(},"usage":)" + std::string(usage) + std::string(timings) + "}\n{\"type\":\"message_stop\"}\n";
    };
    expect(stream(Api::messages, form, whole_reply, kWholeEnd),
           begin + start(0, R"({"type":"thinking","thinking":"","signature":""})") + delta(0, R"({"type":"thinking_delta","thinking":"Let "})") +
               delta(0, R"({"type":"thinking_delta","thinking":"me."})") + stop(0) + start(1, R"({"type":"text","text":""})") +
               delta(1, R"({"type":"text_delta","text":"\"Hi\"\n"})") + delta(1, R"({"type":"text_delta","text":"ü"})") + stop(1) +
               start(2, R"({"type":"tool_use","id":"call_a","name":"get","input":{}})") +
               delta(2, R"({"type":"input_json_delta","partial_json":"{\"p\":"})") + delta(2, R"({"type":"input_json_delta","partial_json":"\"x\"}"})") +
               stop(2) + start(3, R"({"type":"tool_use","id":"call_b","name":"now","input":{}})") +
               delta(3, R"({"type":"input_json_delta","partial_json":"{}"})") + stop(3) +
               end("tool_use", "null", R"({"input_tokens":6,"cache_read_input_tokens":4,"output_tokens":7})"),
           "messages: a stream with everything");
    expect(body(Api::messages, form, whole_reply, kWholeEnd),
           "{" + kMessage + R"({"type":"thinking","thinking":"Let me.","signature":""},{"type":"text","text":"\"Hi\"\nü"},)"
                            R"({"type":"tool_use","id":"call_a","name":"get","input":{"p":"x"}},{"type":"tool_use","id":"call_b","name":"now","input":{}}],)"
                            R"("stop_reason":"tool_use","stop_sequence":null,"usage":{"input_tokens":6,"output_tokens":7,"cache_read_input_tokens":4}})",
           "messages: a body with everything");

    const std::string zero = R"({"input_tokens":0,"cache_read_input_tokens":0,"output_tokens":0})";
    expect(stream(Api::messages, form, nothing, {.timings = R"({"cache_n":0})"}),
           begin + end("end_turn", "null", zero, R"(,"timings":{"cache_n":0})"), "messages: an empty stream");
    const std::string answered = start(0, R"({"type":"text","text":""})") + delta(0, R"({"type":"text_delta","text":"Hi"})") + stop(0);
    expect(stream(Api::messages, form, answer_only, {.reason = "length"}), begin + answered + end("max_tokens", "null", zero),
           "messages: cut short");
    expect(stream(Api::messages, form, answer_only, {.stop = "\n\n"}), begin + answered + end("stop_sequence", R"("\n\n")", zero),
           "messages: a stop string");
    expect(body(Api::messages, form, answer_only, {.stop = "END", .timings = R"({"cache_n":0})"}),
           "{" + kMessage + R"({"type":"text","text":"Hi"}],"stop_reason":"stop_sequence","stop_sequence":"END",)"
                            R"("usage":{"input_tokens":0,"output_tokens":0,"cache_read_input_tokens":0},"timings":{"cache_n":0}})",
           "messages: a stop string in a body");

    // Arguments that are no object cannot be a tool_use block.
    const auto one_call = [](std::string_view arguments, bool complete) {
        return Reply([=](Writer& w, std::string& out) {
            w.call_start(out, 0, "call_a", "get");
            w.call_end(out, 0, complete, arguments, "<get 5>");
        });
    };
    const std::string tail = R"("stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0,"cache_read_input_tokens":0}})";
    for (const std::string_view arguments : {"5", "{\"a\":", "[]"})
        expect(body(Api::messages, form, one_call(arguments, true), {.reason = "tool_calls"}),
               "{" + kMessage + R"({"type":"text","text":"<get 5>"}],"stop_reason":"end_turn",)" + tail, "messages: a call that is none");
    expect(body(Api::messages, form, one_call("", true), {.reason = "tool_calls"}),
           "{" + kMessage + R"({"type":"tool_use","id":"call_a","name":"get","input":{}}],"stop_reason":"tool_use",)" + tail,
           "messages: a call without arguments");
    expect(body(Api::messages, form, one_call("{}", false), {.reason = "length"}),
           "{" + kMessage + R"(],"stop_reason":"max_tokens",)" + tail, "messages: half a call");
}

// ---- Responses -----------------------------------------------------------------------------------------------------

// The whole response object.
std::string response(std::string_view status, const std::string& output, const std::string& usage = "null", const std::string& error = "null") {
    return R"({"id":"resp_<<1>>","object":"response","created_at":T,"status":")" + std::string(status) + R"(","background":false,"error":)" + error +
           R"(,"incomplete_details":)" + (status == "incomplete" ? R"({"reason":"max_output_tokens"})" : "null") +
           R"(,"instructions":null,"max_output_tokens":null,"model":"m","output":[)" + output +
           R"(],"parallel_tool_calls":true,"previous_response_id":null,"reasoning":{"effort":null,"summary":null},"store":false,)"
           R"("temperature":null,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_p":null,"top_logprobs":null,)"
           R"("truncation":"disabled","usage":)" + usage + R"(,"user":null,"metadata":{})" + (status == "completed" ? R"(,"completed_at":T})" : "}");
}

// The events of a Responses stream; the running number is counted here.
class Wanted {
public:
    Wanted& event(std::string_view type, std::string_view members) {
        s_ += R"({"type":"response.)" + std::string(type) + R"(","sequence_number":)" + std::to_string(n_++) + "," + std::string(members) + "}\n";
        return *this;
    }
    Wanted& whole(std::string_view type, const std::string& object) { return event(type, "\"response\":" + object); }
    Wanted& begin() { return whole("created", response("in_progress", "")).whole("in_progress", response("in_progress", "")); }
    const std::string& text() const { return s_; }

private:
    std::string s_;
    int n_ = 0;
};

std::string at(std::string_view item, int index, bool part = false) {
    return R"("item_id":")" + std::string(item) + R"(","output_index":)" + std::to_string(index) + (part ? R"(,"content_index":0)" : "");
}
std::string in(int index, const std::string& item) { return R"("output_index":)" + std::to_string(index) + R"(,"item":)" + item; }
std::string text_part(std::string_view text) {
    return R"({"type":"output_text","text":")" + std::string(text) + R"(","annotations":[],"logprobs":[]})";
}
std::string message(std::string_view id, std::string_view status, const std::string& parts) {
    return R"({"id":")" + std::string(id) + R"(","type":"message","status":")" + std::string(status) + R"(","role":"assistant","content":[)" + parts + "]}";
}
std::string thought(std::string_view id, std::string_view status, std::string_view text, const std::string& more = "") {
    return R"({"id":")" + std::string(id) + R"(","type":"reasoning","status":")" + std::string(status) +
           R"(","summary":[],"content":[{"type":"reasoning_text","text":")" + std::string(text) + "\"}]" + more + "}";
}
std::string call_item(std::string_view id, std::string_view type, std::string_view status, std::string_view call, std::string_view name,
                      std::string_view field, std::string_view input, std::string_view ns = "") {
    return R"({"id":")" + std::string(id) + R"(","type":")" + std::string(type) + R"(","status":")" + std::string(status) + R"(","call_id":")" +
           std::string(call) + R"(","name":")" + std::string(name) + "\",\"" + std::string(field) + "\":\"" + std::string(input) + "\"" +
           (ns.empty() ? "" : R"(,"namespace":")" + std::string(ns) + "\"") + "}";
}

void responses() {
    const Form form{.model = "m"};
    const std::string usage = R"({"input_tokens":10,"input_tokens_details":{"cached_tokens":4},"output_tokens":7,)"
                              R"("output_tokens_details":{"reasoning_tokens":2},"total_tokens":17})";
    const std::string rs = "rs_<<2>>", msg = "msg_<<3>>", fc = "fc_<<4>>", fd = "fc_<<5>>", hi = R"(\"Hi\"\nü)", args = R"({\"p\":\"x\"})";
    const std::string all = thought(rs, "completed", "Let me.") + "," + message(msg, "completed", text_part(hi)) + "," +
                            call_item(fc, "function_call", "completed", "call_a", "get", "arguments", args) + "," +
                            call_item(fd, "function_call", "completed", "call_b", "now", "arguments", "{}");
    Wanted w;
    w.begin();
    w.event("output_item.added", in(0, thought(rs, "in_progress", "")));
    w.event("reasoning_text.delta", at(rs, 0, true) + R"(,"delta":"Let ")").event("reasoning_text.delta", at(rs, 0, true) + R"(,"delta":"me.")");
    w.event("reasoning_text.done", at(rs, 0, true) + R"(,"text":"Let me.")").event("output_item.done", in(0, thought(rs, "completed", "Let me.")));
    w.event("output_item.added", in(1, message(msg, "in_progress", "")));
    w.event("content_part.added", at(msg, 1, true) + ",\"part\":" + text_part(""));
    w.event("output_text.delta", at(msg, 1, true) + R"(,"delta":"\"Hi\"\n","logprobs":[])");
    w.event("output_text.delta", at(msg, 1, true) + R"(,"delta":"ü","logprobs":[])");
    w.event("output_text.done", at(msg, 1, true) + R"(,"text":")" + hi + R"(","logprobs":[])");
    w.event("content_part.done", at(msg, 1, true) + ",\"part\":" + text_part(hi));
    w.event("output_item.done", in(1, message(msg, "completed", text_part(hi))));
    w.event("output_item.added", in(2, call_item(fc, "function_call", "in_progress", "call_a", "get", "arguments", "")));
    w.event("function_call_arguments.delta", at(fc, 2) + R"(,"delta":"{\"p\":")").event("function_call_arguments.delta", at(fc, 2) + R"(,"delta":"\"x\"}")");
    w.event("function_call_arguments.done", at(fc, 2) + R"(,"name":"get","arguments":")" + args + "\"");
    w.event("output_item.done", in(2, call_item(fc, "function_call", "completed", "call_a", "get", "arguments", args)));
    w.event("output_item.added", in(3, call_item(fd, "function_call", "in_progress", "call_b", "now", "arguments", "")));
    w.event("function_call_arguments.delta", at(fd, 3) + R"(,"delta":"{}")");
    w.event("function_call_arguments.done", at(fd, 3) + R"(,"name":"now","arguments":"{}")");
    w.event("output_item.done", in(3, call_item(fd, "function_call", "completed", "call_b", "now", "arguments", "{}")));
    w.whole("completed", response("completed", all, usage));
    expect(stream(Api::responses, form, whole_reply, kWholeEnd), w.text(), "responses: a stream with everything");
    expect(body(Api::responses, form, whole_reply, kWholeEnd), response("completed", all, usage), "responses: a body with everything");

    const std::string zero = R"({"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":0,)"
                             R"("output_tokens_details":{"reasoning_tokens":0},"total_tokens":0})";
    expect(stream(Api::responses, form, nothing, {}), Wanted().begin().whole("completed", response("completed", "", zero)).text(),
           "responses: an empty stream");
    expect(body(Api::responses, form, answer_only, {.reason = "length"}),
           response("incomplete", message("msg_<<2>>", "incomplete", text_part("Hi")), zero), "responses: cut short");
    // A stop string ends the reply inside a call: the reply is complete, the call is not.
    const Reply half = [](Writer& w2, std::string& out) {
        w2.call_start(out, 0, "call_a", "get");
        w2.call_args(out, 0, "{");
        w2.call_end(out, 0, false, "{", "raw");
    };
    expect(body(Api::responses, form, half, {.stop = "x"}),
           response("completed", call_item("fc_<<2>>", "function_call", "incomplete", "call_a", "get", "arguments", "{"), zero),
           "responses: half a call");
}

// The request's fields come back in the response object.
void responses_echo() {
    const Json request(R"({"model": "other", "input": "x", "instructions": "be brief", "max_output_tokens": 100, "parallel_tool_calls": false,
        "temperature": 0.50, "top_p": 1, "top_logprobs": 0, "tool_choice": {"type": "function", "name": "f"}, "tools": [{"type": "function", "name": "f"}],
        "metadata": {"a": "b"}, "text": {"verbosity": "low"}, "reasoning": {"effort": "high", "summary": "auto"}})");
    expect(body(Api::responses, {.model = "m", .request = &request.root()}, nothing, {}),
           R"({"id":"resp_<<1>>","object":"response","created_at":T,"status":"completed","background":false,"error":null,"incomplete_details":null,)"
           R"("instructions":"be brief","max_output_tokens":100,"model":"m","output":[],"parallel_tool_calls":false,"previous_response_id":null,)"
           R"("reasoning":{"effort":"high","summary":"auto"},"store":false,"temperature":0.5,"text":{"verbosity":"low"},)"
           R"("tool_choice":{"type":"function","name":"f"},"tools":[{"type":"function","name":"f"}],"top_p":1,"top_logprobs":0,)"
           R"("truncation":"disabled","usage":{"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":0,)"
           R"("output_tokens_details":{"reasoning_tokens":0},"total_tokens":0},"user":null,"metadata":{"a":"b"},"completed_at":T})",
           "responses: the request's fields");
}

// Custom tools take a text, tools of a namespace have two names, and the thinking comes back encrypted.
void responses_tools() {
    const Json request(R"({"input": "x", "include": ["reasoning.encrypted_content"], "tools": [{"type": "custom", "name": "patch"},
        {"type": "namespace", "name": "ns", "tools": [{"name": "get"}, {"type": "custom", "name": "raw"}]}]})");
    ResponsesInfo info;
    check(responses_to_chat(request.root(), info).has_value(), "the request of the tools");
    const Form form{.model = "m", .responses = &info};   // the response repeats no field here
    const auto call = [](std::string_view name, std::string_view arguments) {
        return Reply([=](Writer& w, std::string& out) {
            w.call_start(out, 0, "call_a", name);
            w.call_args(out, 0, arguments);
            w.call_end(out, 0, true, arguments, "raw");
        });
    };
    const std::string zero = R"({"input_tokens":0,"input_tokens_details":{"cached_tokens":0},"output_tokens":0,)"
                             R"("output_tokens_details":{"reasoning_tokens":0},"total_tokens":0})";
    const std::string id = "ctc_<<2>>";
    const std::string item = call_item(id, "custom_tool_call", "completed", "call_a", "patch", "input", R"(a\n\"b\")");
    Wanted w;
    w.begin();
    w.event("output_item.added", in(0, call_item(id, "custom_tool_call", "in_progress", "call_a", "patch", "input", "")));
    w.event("custom_tool_call_input.delta", at(id, 0) + R"(,"delta":"a\n\"b\"")").event("custom_tool_call_input.done", at(id, 0) + R"(,"input":"a\n\"b\"")");
    w.event("output_item.done", in(0, item)).whole("completed", response("completed", item, zero));
    expect(stream(Api::responses, form, call("patch", R"({"input":"a\n\"b\""})"), {}), w.text(), "a custom tool gets its text whole");

    const auto item_of = [&](std::string_view name, std::string_view arguments, const std::string& want, std::string_view what) {
        expect(body(Api::responses, form, call(name, arguments), {}), response("completed", want, zero), what);
    };
    item_of("ns.raw", R"({"input":"t"})", call_item(id, "custom_tool_call", "completed", "call_a", "raw", "input", "t", "ns"),
            "a custom tool of a namespace");
    item_of("ns.get", R"({"a":1})", call_item("fc_<<2>>", "function_call", "completed", "call_a", "get", "arguments", R"({\"a\":1})", "ns"),
            "a function of a namespace");
    item_of("other", "{}", call_item("fc_<<2>>", "function_call", "completed", "call_a", "other", "arguments", "{}"), "a tool nobody offered");
    item_of("patch", R"({"text": 5})", call_item(id, "custom_tool_call", "completed", "call_a", "patch", "input", R"({\"text\":5})"),
            "other arguments than the text");
    item_of("patch", "oops", call_item(id, "custom_tool_call", "completed", "call_a", "patch", "input", "oops"), "arguments that are no JSON");
    item_of("patch", "", call_item(id, "custom_tool_call", "completed", "call_a", "patch", "input", "{}"), "no arguments");

    const Reply thinks = [](Writer& w2, std::string& out) { w2.text(out, true, "deep"); };
    const auto writer = make_writer(Api::responses, form);
    std::string ignored;
    thinks(*writer, ignored);
    const std::string raw = writer->body({}), sealed = settled(raw);
    const Json answer(raw);
    const json::Value& reasoning = answer["output"][size_t{0}];
    std::string text;
    check(decrypt_reasoning(reasoning["encrypted_content"].as_string(), text) && text == "deep", "encrypted thinking can be read again");
    expect(sealed, response("completed", thought("rs_<<2>>", "completed", "deep", R"(,"encrypted_content":")" + encrypt_reasoning("deep") + "\""), zero),
           "encrypted thinking stands beside the open one");
    const std::string streamed = stream(Api::responses, form, thinks, {});
    check(streamed.find(R"("status":"completed","summary":[],"content":[{"type":"reasoning_text","text":"deep"}],"encrypted_content":)") != streamed.npos,
          "in a stream too");
}

// ---- failures, keep-alives, errors, ids ----------------------------------------------------------------------------

void failures() {
    const auto after = [](Api api) {
        const auto w = make_writer(api, {.model = "m", .stream = true});
        std::string out;
        w->begin(out);
        w->text(out, false, "Hi");
        w->keepalive(out);
        w->failed(out, "it \"broke\"");
        const std::string s = events(out);
        const size_t alive = s.find(": keep-alive\n");
        check(alive != s.npos, "a comment keeps the connection");
        return alive == s.npos ? s : s.substr(alive + 13);
    };
    const std::string openai = R"({"error":{"type":"server_error","message":"it \"broke\""}})" "\n[DONE]\n";
    expect(after(Api::chat), openai, "chat: the engine failed");
    expect(after(Api::completions), openai, "completions: the engine failed");
    expect(after(Api::messages), R"({"type":"error","error":{"type":"api_error","message":"it \"broke\""}})" "\n", "messages: the engine failed");
    expect(after(Api::responses),
           R"({"type":"response.failed","sequence_number":5,"response":)" +
               response("failed", message("msg_<<2>>", "incomplete", text_part("Hi")), "null", R"({"code":"server_error","message":"it \"broke\""})") + "}\n",
           "responses: the engine failed");
}

void error_bodies() {
    for (const Api api : {Api::chat, Api::completions, Api::messages}) {
        const std::string begin = api == Api::messages ? R"({"type":"error",)" : "{";   // Anthropic's form
        expect(error_body(api, "server_error", "m\n"), begin + R"("error":{"type":"server_error","message":"m\n"}})", "an error");
        expect(error_body(api, "t", "m", "p"), begin + R"("error":{"type":"t","param":"p","message":"m"}})", "an error with its field");
        expect(error_body(api, "t", "m", "", "c"), begin + R"("error":{"type":"t","param":null,"code":"c","message":"m"}})", "with a code");
        expect(error_body(api, "t", "m", "p", "c"), begin + R"("error":{"type":"t","param":"p","code":"c","message":"m"}})", "with both");
    }
    expect(error_body(Api::responses, "t", "m"), R"({"error":{"message":"m","type":"t","param":null,"code":null}})", "responses: an error");
    expect(error_body(Api::responses, Refusal{"m", "input[0]", "c"}),
           R"({"error":{"message":"m","type":"invalid_request_error","param":"input[0]","code":"c"}})", "responses: a refusal");
}

void ids() {
    const auto form = [](std::string_view id, std::string_view prefix, size_t digits) {
        bool ok = id.starts_with(prefix) && id.size() == prefix.size() + digits;
        for (size_t i = prefix.size(); ok && i < id.size(); ++i) ok = hex(id[i]);
        check(ok, "the form of " + std::string(id));
    };
    form(make_writer(Api::chat, {})->id(), "chatcmpl-", 24);
    form(make_writer(Api::completions, {})->id(), "cmpl-", 24);
    form(make_writer(Api::messages, {})->id(), "msg_", 24);
    form(make_writer(Api::responses, {})->id(), "resp_", 32);
    form(new_call_id(), "call_", 24);
    check(new_call_id() != new_call_id() && make_writer(Api::chat, {})->id() != make_writer(Api::chat, {})->id(), "ids differ");
}

}  // namespace

int main() {
    chat();
    completions();
    probabilities();
    progress_and_timings();
    usage();
    messages();
    responses();
    responses_echo();
    responses_tools();
    failures();
    error_bodies();
    ids();
    return report();
}
