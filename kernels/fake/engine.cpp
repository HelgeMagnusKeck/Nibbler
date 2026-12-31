// engine.cpp - the fake model's rounds (engine.h).
#include "engine.h"

#include <algorithm>
#include <chrono>

namespace fake {

using namespace nibbler;

namespace {
constexpr size_t kTokensPerRound = 3;
}

FakeEngine::FakeEngine(const FakeFront& front, const EngineOptions& options)
    : front_(front), options_(options), slots_(static_cast<size_t>(options.slots)) {
    thread_ = std::thread([this] { run(); });
}

FakeEngine::~FakeEngine() {
    {
        std::lock_guard lock(mu_);
        quit_ = true;
    }
    wake_.notify_all();
    thread_.join();
}

Result<uint64_t> FakeEngine::submit(const Request& r, Sink* sink) {
    // The prompt comes back as the class the front made.
    const auto& prompt = static_cast<const FakePrompt&>(*r.prompt);
    const size_t read = prompt.ids.size() + r.more.size();
    if (read >= static_cast<size_t>(options_.context))
        return fail("the prompt has {} tokens, the context holds {}", read, options_.context);
    auto job = std::make_unique<Job>();
    job->sink = sink;
    job->reply = prompt.reply;
    // `more` is what an earlier request already wrote of the reply.
    job->written = std::min(r.more.size(), job->reply.size() - 1);
    job->reply.erase(job->reply.begin(), job->reply.begin() + static_cast<ptrdiff_t>(job->written));
    job->written = 0;
    job->stop_ids.assign(r.stop_ids.begin(), r.stop_ids.end());
    job->prompt_tokens = static_cast<int32_t>(read);
    job->max_tokens = r.max_tokens;
    uint64_t id;
    {
        std::lock_guard lock(mu_);
        id = job->id = ++last_id_;
        queue_.push_back(std::move(job));
    }
    wake_.notify_all();
    return id;
}

void FakeEngine::cancel(uint64_t request) {
    {
        std::lock_guard lock(mu_);
        cancelled_.push_back(request);
    }
    wake_.notify_all();
}

Status FakeEngine::status() const {
    std::lock_guard lock(mu_);
    Status s = status_;
    s.queued = static_cast<int32_t>(queue_.size());
    return s;
}

bool FakeEngine::busy() const {
    return std::ranges::any_of(slots_, [](const auto& j) { return j != nullptr; });
}

Status FakeEngine::describe() const {
    Status s;
    s.rounds = rounds_;
    s.context = options_.context;
    for (const auto& j : slots_) {
        Slot slot;
        if (j) {
            slot.state = SlotState::writing;
            slot.request = j->id;
            slot.prompt_tokens = slot.read = j->prompt_tokens;
            slot.written = static_cast<int32_t>(j->written), slot.max_tokens = j->max_tokens;
            slot.context_used = slot.prompt_tokens + slot.written;
        }
        s.slots.push_back(slot);
    }
    return s;
}

void FakeEngine::run() {
    while (admit()) {
        {
            // A real engine starts the GPU's work here and waits for it: in its turn, which ends when the work has ended.
            Turn turn(options_.turns);
            if (options_.round_ms > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(options_.round_ms));
        }
        ++rounds_;
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i]) write_some(static_cast<int32_t>(i), *slots_[i]);
    }
}

// Tells the others how things stand, waits until there is work, and takes what has come.
bool FakeEngine::admit() {
    std::unique_lock lock(mu_);
    status_ = describe();
    wake_.wait(lock, [&] { return quit_ || busy() || !queue_.empty(); });
    if (quit_ && !busy() && queue_.empty()) return false;
    for (auto& slot : slots_)
        if (!slot && !queue_.empty()) {
            slot = std::move(queue_.front());
            queue_.pop_front();
        }
    for (const uint64_t id : cancelled_) {
        for (const auto& j : slots_)
            if (j && j->id == id) j->cancelled = true;
        for (const auto& j : queue_)
            if (j->id == id) j->cancelled = true;
    }
    cancelled_.clear();
    status_ = describe();
    return true;
}

void FakeEngine::write_some(int32_t slot, Job& job) {
    if (job.cancelled) return end(slot, FinishReason::cancelled);
    const int32_t room = std::min(job.max_tokens, options_.context - job.prompt_tokens);
    size_t n = std::min({kTokensPerRound, job.reply.size() - job.written, static_cast<size_t>(room) - job.written});
    const std::span<const int32_t> ids = std::span(job.reply).subspan(job.written, n);
    // The reply ends with the first end token or stop id; that one is delivered.
    bool stopped = false;
    for (size_t i = 0; i < ids.size() && !stopped; ++i)
        if (ids[i] == front_.id(Control::end) || std::ranges::find(job.stop_ids, ids[i]) != job.stop_ids.end())
            stopped = true, n = i + 1;
    job.written += n;
    job.sink->tokens(ids.first(n), {});
    if (stopped) end(slot, FinishReason::stop);
    else if (job.written >= static_cast<size_t>(room)) end(slot, FinishReason::length);
}

void FakeEngine::end(int32_t slot, FinishReason reason) {
    const std::unique_ptr<Job> job = std::move(slots_[static_cast<size_t>(slot)]);
    Finish f;
    f.reason = reason;
    f.slot = slot;
    f.prompt_tokens = job->prompt_tokens;
    f.written = f.decoded = static_cast<int32_t>(job->written);
    job->sink->done(f);
}

}  // namespace fake
