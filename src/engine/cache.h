// cache.h - the conversation cache of design A17 (M6): conversations keep their KV cells in place in the paged pool
// (pages reference counted, src/engine/core.h) and their other state in snapshots in the pinned host pool. A new
// request matches the longest common token-id prefix with a cached or running conversation, resumes from the latest
// snapshot at or before it and reads only the rest. Exact by F4: a resumed slot holds the same bits as a fresh read.
// Host bookkeeping only; every GPU copy is a Core call. Used on the launch thread.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/engine/core.h"

namespace fp4::engine {

class ConvCache {
public:
    // max_snaps: snapshots one conversation keeps at most (its first, the root, and the newest ones).
    explicit ConvCache(Core& core, int max_snaps = 4);

    bool enabled() const { return core_.snapshot_count() > 0; }

    struct Match {
        int conv = -1;          // -1: nothing usable
        int pos = 0;            // the restart position (a snapshot's position)
        int snap = -1;
        int lcp = 0;            // common prefix with that conversation
        bool takeover = false;  // an idle conversation the request continues as a whole: it is reused, not copied
    };
    // The best restart point for a prompt: the latest snapshot <= min(common prefix, limit) of any conversation.
    Match find(std::span<const int32_t> ids, int limit) const;

    // Token ids here (find, open, close) are the ones the cache matches: image and video cells hold their media keys
    // (mrope.h media_key), so only the same media in the same cells match; Core::resume gets the pad ids back.
    // Opens the conversation of a request in `slot`: resumes it from `m` (Core::resume) or, without a match, resets
    // the slot. `ids` = the request's prompt. Returns the conversation id (>= 0), -2 when the cache is disabled (the
    // slot was reset, nothing is tracked), or -1 with *error.
    int open(int slot, std::span<const int32_t> ids, const Match& m, std::string* error);
    // Snapshot of a running conversation at its slot's position (design A17 points: root, end of the last turn).
    // Evicts idle conversations when the pool is full; false only on a GPU error. Skipped (true) when no entry can
    // be had or the position already has one.
    bool snapshot(int conv, std::string* error);
    // The request ended: the conversation becomes idle (evictable) with its committed tokens, references on its
    // pages and, if `consistent` (the slot is not in the middle of a chunk), a snapshot at its end (design A17 (3)).
    // The caller resets the slot afterwards.
    bool close(int conv, std::span<const int32_t> committed, bool consistent, std::string* error);
    // Forgets a running conversation (its snapshots are released; the slot keeps its pages until reset).
    void drop(int conv);
    // Evicts idle conversations, least recently used first, until `pages` KV pages are free. False if impossible.
    bool make_room(int pages);

    struct Stats {
        int conversations = 0, idle = 0, snapshots_used = 0, snapshots = 0;
        int64_t lookups = 0, hits = 0, tokens_reused = 0, evictions = 0, snapshots_taken = 0;
        double save_ms = 0, restore_ms = 0;   // totals
    };
    Stats stats() const;

private:
    struct Conv {
        bool used = false, live = false;
        int slot = -1;
        std::vector<int32_t> tokens;                // live: the request's prompt; idle: the committed ids
        std::vector<int> pages;                     // idle only: references held by the cache
        std::vector<std::pair<int, int>> snaps;     // (position, pool entry), ascending
        uint64_t stamp = 0;
    };
    int new_conv();
    int alloc_snap(int keep_conv);
    void release_snap(int e);
    void evict(int c);
    bool evict_lru(int except);

    Core& core_;
    int max_snaps_;
    std::vector<Conv> convs_;
    std::vector<int> snap_ref_;
    uint64_t clock_ = 0;
    mutable Stats st_{};
};

}  // namespace fp4::engine
