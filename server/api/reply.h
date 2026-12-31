// reply.h - from the engine's thread to the thread that answers the client: how far the prompt is read, the tokens of
// one request, and its end.
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "sdk/api/kernel.h"

namespace nibbler::api {

// The sink of one request. It must live until take() has said that the request is over.
class Reply final : public Sink {
public:
    // What came since the last look.
    struct News {
        struct Info {
            float logprob = 0;
            uint32_t first = 0, count = 0;       // its alternatives in `top`
        };
        std::vector<int32_t> ids;
        std::vector<Info> info;                  // one per id when the request asked for it, else empty
        std::vector<NibAlternative> top;
        bool has_progress = false;
        Progress progress;                       // the latest
        int32_t rounds = 0;                      // in how many rounds the ids were written

        void clear() {
            ids.clear(), info.clear(), top.clear();
            has_progress = false, rounds = 0;
        }
    };

    // The engine's thread. Each call copies and wakes the reader; none blocks for longer than a copy takes.
    void progress(const Progress& p) override {
        {
            std::lock_guard lock(mu_);
            news_.progress = p;
            news_.has_progress = true;
        }
        wake_.notify_one();
    }
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) override {
        {
            std::lock_guard lock(mu_);
            news_.ids.insert(news_.ids.end(), ids.begin(), ids.end());
            for (const TokenInfo& t : info) {
                news_.info.push_back({t.logprob, static_cast<uint32_t>(news_.top.size()), static_cast<uint32_t>(t.top.size())});
                news_.top.insert(news_.top.end(), t.top.begin(), t.top.end());
            }
            ++news_.rounds;
        }
        wake_.notify_one();
    }
    void done(const Finish& f) override {
        std::lock_guard lock(mu_);
        finish_ = f;
        error_ = f.error;
        finish_.error = error_;
        done_ = true;
        // Under the lock: the reader may return and destroy this object as soon as it sees done_.
        wake_.notify_one();
    }

    // The reader. Waits up to `limit` for something new, replaces `news` with it, and returns whether the request is
    // over. Tokens may come together with the end.
    bool take(News& news, std::chrono::milliseconds limit) {
        news.clear();
        std::unique_lock lock(mu_);
        wake_.wait_for(lock, limit, [&] { return done_ || news_.has_progress || !news_.ids.empty(); });
        std::swap(news, news_);
        return done_;
    }
    // After the end.
    const Finish& finish() const { return finish_; }

private:
    std::mutex mu_;
    std::condition_variable wake_;
    News news_;
    Finish finish_;
    std::string error_;
    bool done_ = false;
};

}  // namespace nibbler::api
