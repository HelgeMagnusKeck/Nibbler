// turns.h - whose turn it is on the GPU, among the engines that are loaded side by side (sdk/api/kernel.h, class Turns).
//
// The turn goes to the engine that has used the GPU least since it began to want it, so two busy models get the same
// time, however long their units are. An engine that is alone pays one atomic load after each unit.
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

#include "sdk/api/kernel.h"

namespace nibbler::models {

class TurnGate {
public:
    TurnGate() = default;
    TurnGate(const TurnGate&) = delete;
    TurnGate& operator=(const TurnGate&) = delete;

    // One engine's side of the gate. The gate must outlive it, and nobody may hold or want its turn when it goes.
    std::unique_ptr<Turns> lane();

private:
    class Lane;

    Lane* first() const;               // of those that wait; null: nobody does
    void hand_to(Lane*);               // null: the turn is free
    void release();                    // one holder less; the last one hands the turn on

    std::mutex mu_;                    // guards everything below and the lanes
    std::vector<Lane*> lanes_;
    Lane* holder_ = nullptr;
    int holds_ = 0;                    // how many of the holder's threads are in their turn
    double since_ = 0;                 // when it got the turn, mono_ms()
    bool passing_ = false;             // the holder lets others go first: its threads leave, and none comes in
    std::atomic<int> waiting_ = 0;     // threads that wait, of all lanes
};

}  // namespace nibbler::models
