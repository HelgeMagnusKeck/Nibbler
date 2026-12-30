// monitor.h - what the server remembers about requests: the last 100 of them with their input, growing output, thinking
// and calls (GET /api/monitor), and the finished ones with running totals (GET /metrics). The connections' threads
// write here, never an engine's.
#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/json/json.h"

namespace nibbler::watch {

// A text that is kept up to a number of characters. `cut` once something was dropped; nothing is added after that.
struct LimitedText {
    std::string text;
    size_t chars = 0;
    bool cut = false;
    // `piece`: whole characters of valid UTF-8.
    void add(std::string_view piece, size_t limit);
};

inline constexpr size_t kMonitorChars = 131072;   // of each input, output, thinking, answer and call's arguments
inline constexpr size_t kMonitorRecords = 100;
inline constexpr size_t kMonitorTools = 128;
inline constexpr size_t kMonitorCalls = 64;

// What the agents view reads from a request's input, once (agents.cpp).
struct AgentFacts;

// One request. The thread that answers it fills it in while other threads read it, each under `mu`. All texts are
// valid UTF-8.
struct MonitorRecord {
    std::mutex mu;                    // guards everything below; `id` and `path` never change
    std::string id;                   // 12 hexadecimal digits
    std::string path;                 // the route
    std::string asked;                // the model the request names; empty: none
    std::string model;                // the id of the model that answers; empty until it is chosen
    double started_at = 0;            // arrival, seconds since 1970
    double finished_at = -1;          // < 0: running
    std::string state = "queued";     // queued, generating, completed, cancelled (the client left), error
    bool stream = false;
    std::string response_format = "null";   // JSON text
    LimitedText input;                // request_text() of the request, or its body when that is not JSON; added at once
    LimitedText output, reasoning;    // the answer's text and the thinking, as they come
    LimitedText response;             // the body of a reply that was not streamed
    std::string tools = "[]";         // tools_text() of the tools offered
    struct Call {
        std::string id, name;
        LimitedText arguments;
    };
    std::vector<Call> calls;          // at most kMonitorCalls
    bool calls_cut = false;           // there were more
    std::string error;                // empty: none
    int http_status = 0;              // 0: not answered yet
    std::string usage = "null", timings = "null";   // JSON text
    double first_token_s = -1;        // from arrival to the first token; < 0: none yet
    uint64_t seed = 0;
    bool has_seed = false;

    // For the agents view, not in the monitor's JSON.
    int32_t slot = -1;                // where it runs or ran; -1: not known yet
    int32_t prompt_tokens = 0;        // known once the prompt is made
    int32_t output_tokens = 0;        // written so far
    std::shared_ptr<const AgentFacts> agent_facts;   // set by agents.cpp once the input is there
};

// A request as MonitorRecord::input keeps it: JSON with an indent of two spaces, one member or message after the
// other. The agents view finds the messages by that form when the text was cut.
std::string request_text(const json::Value& request);

// The tools of a request in the form of OpenAI's chat completions, as MonitorRecord::tools keeps them: a JSON array of
// {name, description, params: [{name, type, required, description}]} with shortened descriptions, at most
// kMonitorTools of them.
std::string tools_text(const json::Value& tools);

// The last requests. Any thread.
class Monitor {
public:
    // A new record, listed at once. Beyond kMonitorRecords the oldest finished one goes; running ones stay.
    std::shared_ptr<MonitorRecord> open(std::string_view path, double started_at);
    // GET /api/monitor: every record without its texts, the newest first.
    std::string list_json() const;
    // GET /api/monitor?id=: appends one record with its texts. False if there is none with this id.
    bool detail_json(std::string_view id, std::string& out) const;
    // POST /api/monitor/clear: drops the finished records and returns how many still run.
    size_t clear();
    // The listed records, the newest first. Read each under its own mutex.
    std::vector<std::shared_ptr<MonitorRecord>> snapshot() const;

private:
    mutable std::mutex mu_;           // taken before a record's, never after it
    std::deque<std::shared_ptr<MonitorRecord>> records_;   // the newest first
};

// One line of `requests` in /metrics.
struct FinishedRequest {
    std::string id, path, finish;
    std::string model;                // the id of the model that answered
    int32_t slot = -1;                // -1: it never ran
    double time = 0, duration_s = 0;  // arrival, seconds since 1970, and from then to the end
    int32_t prompt_tokens = 0, reused = 0, output_tokens = 0;   // reused: taken from the conversation cache
    double prompt_ms = 0, decode_ms = 0;
    double decode_tok_s = -1;         // tokens written per second; < 0 for a reply too short to have a speed
    double ttft_s = -1;               // from arrival to the first token; < 0: there was none
    double draft_len = 0;             // drafted tokens kept per round, the mean
    int32_t drafts_offered = 0, drafts_accepted = 0;
};

// The finished requests: the last 12, and totals since the start. Any thread.
class Metrics {
public:
    // `since`: the server's start, seconds since 1970.
    explicit Metrics(double since);
    void add(const FinishedRequest& r);
    // GET /metrics. `engine`: JSON text for the member "engine", what the loaded model's engine reports; empty: the
    // member is left out. "totals" is over all models, "models" has the totals of each by its id.
    std::string json(std::string_view engine) const;

private:
    struct ModelTotals {
        int64_t requests = 0, prompt = 0, cached = 0, output = 0;
    };
    mutable std::mutex mu_;
    std::deque<FinishedRequest> last_;   // the newest first
    int64_t since_;
    int64_t requests_ = 0, prompt_ = 0, reused_ = 0, written_ = 0;
    double prompt_ms_ = 0, decode_ms_ = 0;
    std::map<std::string, ModelTotals, std::less<>> models_;
};

}  // namespace nibbler::watch
