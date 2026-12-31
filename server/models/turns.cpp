// turns.cpp - handing the GPU's turn from engine to engine (turns.h).
#include "server/models/turns.h"

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <optional>

#include "server/base/base.h"

namespace nibbler::models {

// An engine that takes its turn again this soon after it gave it back is still busy: it does the same work as one that
// holds its turn and passes.
constexpr double kStillBusyMs = 50;

class TurnGate::Lane final : public Turns {
public:
    explicit Lane(TurnGate& gate) : gate_(gate) {
        std::lock_guard lock(gate_.mu_);
        gate_.lanes_.push_back(this);
    }
    ~Lane() override {
        std::lock_guard lock(gate_.mu_);
        std::erase(gate_.lanes_, this);
    }

    void take() override {
        std::unique_lock lock(gate_.mu_);
        if (gate_.holder_ != this && waiting == 0 && !busy()) used = level();
        if (!gate_.holder_) gate_.hand_to(this);
        if (gate_.holder_ != this || gate_.passing_) wait(lock);
        ++gate_.holds_;
    }

    bool try_take() override {
        std::lock_guard lock(gate_.mu_);
        if (gate_.waiting_ > 0 || (gate_.holder_ && gate_.holder_ != this)) return false;
        if (!gate_.holder_) gate_.hand_to(this);
        ++gate_.holds_;
        return true;
    }

    void give() override {
        std::lock_guard lock(gate_.mu_);
        gate_.release();
    }

    void pass() override {
        if (gate_.waiting_.load(std::memory_order_relaxed) == 0) return;
        std::unique_lock lock(gate_.mu_);
        if (!gate_.passing_) {
            const Lane* other = gate_.first();
            if (!other || other->used > used_now()) return;
            gate_.passing_ = true;
        }
        // It waits before it lets go: it may be due again at once.
        wait(lock, [&] { gate_.release(); });
        ++gate_.holds_;
    }

    bool wanted() const override {
        if (gate_.waiting_.load(std::memory_order_relaxed) > 0) return true;
        std::lock_guard lock(gate_.mu_);
        return std::ranges::any_of(gate_.lanes_, [&](const Lane* l) { return l != this && l->busy(); });
    }

    // Everything below: with the gate's lock held.
    double used_now() const { return used + (gate_.holder_ == this ? mono_ms() - gate_.since_ : 0); }

    // It has no turn and wants none, but had one a moment ago.
    bool busy() const { return mono_ms() - ended < kStillBusyMs; }

    double used = 0;                // milliseconds of finished turns
    double ended = -kStillBusyMs;   // when the last one ended, mono_ms()
    int waiting = 0;                // its threads that wait
    std::condition_variable turn;

private:
    // Where an engine begins that did not want the turn until now: level with the one that is served next, so its idle
    // time neither counts for it nor against it.
    double level() const {
        std::optional<double> least;
        for (const Lane* l : gate_.lanes_)
            if (l == gate_.holder_ || l->waiting > 0) least = std::min(least.value_or(l->used_now()), l->used_now());
        return least.value_or(used);
    }
    void wait(std::unique_lock<std::mutex>& lock, const std::function<void()>& then = {}) {
        ++waiting, ++gate_.waiting_;
        if (then) then();
        turn.wait(lock, [&] { return gate_.holder_ == this && !gate_.passing_; });
        --waiting, --gate_.waiting_;
    }

    TurnGate& gate_;
};

std::unique_ptr<Turns> TurnGate::lane() { return std::make_unique<Lane>(*this); }

TurnGate::Lane* TurnGate::first() const {
    Lane* best = nullptr;
    for (Lane* l : lanes_)
        if (l != holder_ && l->waiting > 0 && (!best || l->used < best->used)) best = l;
    return best;
}

void TurnGate::hand_to(Lane* l) {
    holder_ = l;
    since_ = mono_ms();
    passing_ = false;
    if (l) l->turn.notify_all();
}

void TurnGate::release() {
    if (--holds_ > 0) return;
    holder_->used = holder_->used_now();
    holder_->ended = mono_ms();
    holder_ = nullptr;   // it may be among those that wait
    hand_to(first());
}

}  // namespace nibbler::models
