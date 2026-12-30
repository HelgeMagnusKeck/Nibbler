// engine.h - the full fake model's engine: a queue, slots and one thread that runs rounds, with every ability of the
// interface. What a request writes stands in its prompt's script; the engine adds what is an engine's business: the
// limit of the thinking, the grammar, drafts, stops, the conversation cache.
#pragma once

#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "cache.h"
#include "front.h"

namespace fake_full {

class FullEngine final : public nibbler::Engine {
public:
    // `pool`: bytes for the conversation cache. `store`: the folder for what outlives the engine; empty: nothing does.
    FullEngine(const FullFront& front, const Settings& settings, uint64_t pool, std::string_view store,
               nibbler::Turns* turns);
    ~FullEngine() override;

    nibbler::Result<> prepare(nibbler::Prompt& prompt, bool cache) override;
    nibbler::Result<uint64_t> submit(const nibbler::Request&, nibbler::Sink*) override;
    void cancel(uint64_t request) override;
    nibbler::Status status() const override;
    std::string extras() const override;
    uint64_t trim(uint64_t bytes) override;
    uint64_t routes(uint64_t since, size_t most, std::vector<nibbler::Route>& out) const override;

private:
    using Clock = std::chrono::steady_clock;
    struct Job {
        uint64_t id = 0;
        nibbler::Sink* sink = nullptr;
        // the request, copied: its spans end with submit()
        std::vector<int32_t> stop_ids, prediction, after_thinking;
        std::string salt;
        bool cache = true, one_call = false;
        int32_t max_tokens = 0, top_logprobs = -1, think_budget = 0, think_loop = 0;
        std::shared_ptr<const nibbler::Grammar> grammar;
        nibbler::GrammarStart grammar_start = nibbler::GrammarStart::reply;
        int32_t grammar_trigger = -1;

        std::vector<int32_t> keys;           // the tokens as the cache compares them: the prompt's, then the written
        std::vector<Step> script;
        size_t at = 0;                       // the next step
        bool lost = false;                   // the grammar has led away from the script
        std::deque<int32_t> forced;          // what the engine writes itself: the wrap-up, the opening of a call
        bool thinking = false, may_think = false, wrapped_up = false, in_call = false;
        int32_t thought = 0, last = -1, equal = 0;   // tokens of thinking; the latest and how often in a row
        std::unique_ptr<nibbler::GrammarState> state;   // null: every token may come next
        int32_t steered = 0;                 // tokens the grammar has put in the place of the script's
        size_t predicted = 0;                // where the reply is in the prediction

        int32_t slot = -1;                   // -1: queued
        int32_t prompt_tokens = 0, cached = 0, read = 0, written = 0;
        int32_t drafted = 0, drafts_kept = 0, prediction_kept = 0, rounds = 0;
        double slow_ms = 0, first_token_s = -1, prompt_ms = -1;
        Clock::time_point submitted, started, read_end, latest;
        bool cancelled = false;
        std::string error;
        bool reading() const { return read < prompt_tokens; }
    };

    // submit()'s parts, on the caller's thread
    nibbler::Result<> check(const nibbler::Request&, const FullPrompt&) const;
    void follow(Job& job, std::span<const int32_t> more) const;
    // The rest is the engine's thread's, with the lock held.
    void run();
    void admit();
    void read_some(Job& job);
    void write_some(Job& job);
    std::vector<int32_t> propose(Job& job, bool& predicted);
    bool act(Job& job, std::optional<nibbler::FinishReason>& over);
    int32_t choose(nibbler::GrammarState& state, int32_t wanted, int32_t steered);
    std::optional<nibbler::FinishReason> written(Job& job, int32_t wanted, int32_t id);
    static void skip_past(Job& job, int32_t token);
    void deliver(Job& job);
    void end(std::unique_ptr<Job> job, nibbler::FinishReason reason);
    void give_up();

    const FullFront& front_;
    const Settings settings_;
    nibbler::Turns* const turns_;            // the GPU's; null: no other engine is open
    const std::string store_;
    int64_t starts_ = 0, conversations_before_ = 0;   // from the store

    mutable std::mutex mu_;                  // guards everything below up to the thread
    std::condition_variable wake_;
    std::deque<std::unique_ptr<Job>> queue_;
    std::vector<std::unique_ptr<Job>> slots_;
    ConversationCache conversations_;
    std::deque<nibbler::Route> routes_;      // the newest
    uint64_t last_id_ = 0, last_route_ = 0, rounds_ = 0;
    int64_t grammar_tokens_ = 0, refused_tokens_ = 0;
    bool quit_ = false, hanging_ = false, failed_ = false;
    // of the running round: its tokens, what the model wanted in their place, and their probabilities
    std::vector<int32_t> ids_, wanted_, allowed_;
    std::vector<uint32_t> bits_;
    std::vector<NibAlternative> alternatives_;
    std::vector<nibbler::TokenInfo> info_;

    mutable std::mutex pictures_mu_;
    std::map<uint64_t, std::vector<uint32_t>> pictures_;   // what has been seen, by the content's hash
    int64_t pictures_read_ = 0;

    std::thread thread_;
};

}  // namespace fake_full
