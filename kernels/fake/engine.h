// engine.h - the fake model's engine: a queue, slots, and one thread that runs rounds. In each round every slot that
// has a request writes a few tokens of the reply its prompt carries. The slots belong to that thread alone; what other
// threads need goes through the lock, which is never held during a round.
#pragma once

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "front.h"

namespace fake {

struct EngineOptions {
    int32_t context = 0;
    int32_t slots = 0;
    double round_ms = 0;   // how long a round takes
    nibbler::Turns* turns = nullptr;   // the GPU's, if other engines are open too
};

class FakeEngine final : public nibbler::Engine {
public:
    FakeEngine(const FakeFront& front, const EngineOptions& options);
    ~FakeEngine() override;

    nibbler::Result<uint64_t> submit(const nibbler::Request&, nibbler::Sink*) override;
    void cancel(uint64_t request) override;
    nibbler::Status status() const override;

private:
    struct Job {
        uint64_t id = 0;
        nibbler::Sink* sink = nullptr;
        std::vector<int32_t> reply;       // what is written, `written` of it so far
        std::vector<int32_t> stop_ids;
        size_t written = 0;
        int32_t prompt_tokens = 0, max_tokens = 0;
        bool cancelled = false;
    };
    // All of these on the engine's thread.
    void run();
    bool admit();                                // before a round; false: the engine ends
    void write_some(int32_t slot, Job& job);     // one round of one slot
    void end(int32_t slot, nibbler::FinishReason reason);
    bool busy() const;
    nibbler::Status describe() const;

    const FakeFront& front_;
    const EngineOptions options_;
    // The engine thread's.
    std::vector<std::unique_ptr<Job>> slots_;
    uint64_t rounds_ = 0;

    mutable std::mutex mu_;                      // guards everything below
    std::condition_variable wake_;
    std::deque<std::unique_ptr<Job>> queue_;
    std::vector<uint64_t> cancelled_;            // requests to end, not seen by the engine's thread yet
    nibbler::Status status_;                     // as of the last round
    uint64_t last_id_ = 0;
    bool quit_ = false;
    std::thread thread_;
};

}  // namespace fake
