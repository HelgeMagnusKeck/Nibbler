// cache.h - the conversation cache of design A17 (M6): conversations keep their KV cells in place in the paged pool
// (pages reference counted, src/engine/core.h) and their other state in snapshots in the pinned host pool. A new
// request matches the longest common token-id prefix with a cached or running conversation, resumes from the latest
// snapshot at or before it and reads only the rest. Exact by F4: a resumed slot holds the same bits as a fresh read.
// Host bookkeeping only; every GPU copy is a Core call. Used on the launch thread.
#pragma once

#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/engine/core.h"
#include "src/server/engine_api.h"

namespace fp4::engine {

class DiskStore;

class ConvCache {
public:
    // max_snaps: snapshots one conversation keeps at most (its first, the root, and the newest ones).
    explicit ConvCache(Core& core, int max_snaps = 4);
    ~ConvCache();   // waits for the host tier's copies in flight

    bool enabled() const { return core_.snapshot_count() > 0; }

    struct Match {
        int conv = -1;          // -1: nothing usable
        int pos = 0;            // the restart position (a snapshot's position)
        int snap = -1;
        int lcp = 0;            // common prefix with that conversation
        bool takeover = false;  // an idle conversation the request continues as a whole: it is reused, not copied
        int common = 0;         // the longest common prefix with any conversation of the same salt, snapshot or not
                                // (<= limit): where the prompt leaves what the cache has seen
    };
    // The best restart point for a prompt: the latest snapshot <= min(common prefix, limit) of any conversation with
    // the same salt (the request's cache_salt; empty: none). Different salts never share cells.
    // div (lever 47): when the prompt leaves the idle conversation it continues (the one with the longest common
    // prefix) before that conversation's end, what fp4::cache_divergence says, with resume = the match's position;
    // counted in Stats either way. Untouched otherwise.
    Match find(std::span<const int32_t> ids, int limit, std::string_view salt = {}, CacheDivergence* div = nullptr) const;
    // The restart position find() would give now, or a host-tier conversation's if later (lever 55: the batch ranks
    // waiting reads by the tokens they have left). No stats, no copies; 0 without a match or with the cache off.
    int restart_estimate(std::span<const int32_t> ids, int limit, std::string_view salt = {}) const;

    // Token ids here (find, open, close) are the ones the cache matches: image and video cells hold their media keys
    // (mrope.h media_key), so only the same media in the same cells match; Core::resume gets the pad ids back.
    // Opens the conversation of a request in `slot`: resumes it from `m` (Core::resume) or, without a match, resets
    // the slot. `ids` = the request's prompt. Returns the conversation id (>= 0), -2 when the cache is disabled (the
    // slot was reset, nothing is tracked), or -1 with *error. `salt`: the request's cache_salt (the match came from
    // find with the same one); the conversation keeps it.
    int open(int slot, std::span<const int32_t> ids, const Match& m, std::string* error, std::string_view salt = {});
    // Snapshot of a running conversation at its slot's position (design A17 points: root, end of the last turn).
    // A full pool gives up idle conversations' older entries first and evicts whole idle conversations only when each
    // is down to the entry its next turn resumes from (alloc_snap); false only on a GPU error. Skipped (true) when no entry can
    // be had or the position already has one.
    bool snapshot(int conv, std::string* error);
    // The same at position `pos` < the slot's position, from the snapshot the slot's last read took inside its chunks
    // (Core::snapshot_save_staged; call it right after that read).
    bool snapshot_staged(int conv, int pos, std::string* error);
    // The request ended: the conversation becomes idle (evictable) with its committed tokens, references on its
    // pages and, if `consistent` (the slot is not in the middle of a chunk), a snapshot at its end (design A17 (3)).
    // The caller resets the slot afterwards.
    bool close(int conv, std::span<const int32_t> committed, bool consistent, std::string* error);
    // Exact repeats (docs/LEVERS.md 84, README "Exact repeats"): the state a read ended with (its slot at P - 1) as an
    // entry of its own, Conv::end: find() resumes a request whose prompt holds those P - 1 tokens there, so an exact
    // repeat reads nothing. Outside max_snaps (it displaces no point a later turn resumes from) and the first entry a
    // full pool gives up (alloc_snap); alloc_end takes one only where no later turn loses its point. end_begin right after
    // the read (Core::end_save_begin), end_finish right after the slot's first decode window (Core::end_save_finish),
    // end_abort when the request ends before it. false only on a GPU error.
    bool end_begin(int conv, std::string* error);
    bool end_finish(int conv, std::string* error);
    void end_abort(int conv);
    // Forgets a running conversation (its snapshots are released; the slot keeps its pages until reset).
    void drop(int conv);
    // Evicts idle conversations, least recently used first, until `pages` KV pages are free. False if impossible.
    // With the host tier the evicted ones go there (the call waits for their copies).
    bool make_room(int pages);

    // Host tier (Core::host_blocks, README "Host tier"): an evicted conversation's KV pages and snapshots are copied
    // to pinned Windows RAM (LRU there too) and copied back when a later request matches it best. Before a request's
    // find/open the batch calls prepare() until it says ready (false: copies are in flight, back or out to make room;
    // wait_copies(), or with host_waits() false call again after the next round: the copies then run beside the
    // rounds). Without the host tier prepare() is always ready and nothing changes.
    bool host_enabled() const { return host_on_; }
    // The batch waits for the copies at once (default): beside writers they share the memory with the rounds, and
    // waiting gives them the whole of it (lever 36). NIBBLER_HOST_WAIT=0: copies beside the rounds, as before.
    bool host_waits() const { return host_wait_; }
    void set_host(bool on);   // tests: a core with the host tier, the cache without it (on needs the core's tier)
    // ids, limit: as find(); read_pages: the KV pages the slot will hold for the read (prompt and first rounds).
    // salt: the request's cache_salt, as find()
    bool prepare(std::span<const int32_t> ids, int limit, int read_pages, bool* ready, std::string* error,
                 std::string_view salt = {});
    bool wait_copies(std::string* error);
    // Tests: every idle conversation to the host tier (waits for the copies). False on a copy error.
    bool evict_all_to_host(std::string* error);

    // Disk store (README "Disk store", cache_disk.cpp; lever 70): conversations written at a clean stop and read back
    // after a restart, through the host tier (no effect without it). set_disk: the store (null: none); prepare() then
    // reads a stored conversation into the host tier when it would restart the request later than both tiers.
    void set_disk(DiskStore* store) { disk_ = store; }
    // The stop: the idle conversations of both tiers, the most recently used first, while the store's cap holds;
    // older files the cap still has room for stay, the rest are deleted. Waits for its copies; afterwards the cache
    // holds nothing (call it last). *note: what it wrote, in one line. False on a failed copy or write (it goes on
    // with the next conversation after a failed write).
    bool disk_save(std::string* note);
    // Read ahead (lever 54, src/engine README "Read ahead"): a conversation the batch reads while it idles, in the form
    // a client that drops the thinking sends the last reply back. It forks from the conversation it continues without
    // touching that one (no LRU refresh, not marked branched or superseded, no snapshots inherited), keeps the one
    // snapshot at its end and takes only a free entry for it (close), and is the first to go when a request needs pages
    // or an entry. A request that continues it whole takes it over: then it is an ordinary conversation.
    // find_ahead: find() without the counters and the divergence report.
    Match find_ahead(std::span<const int32_t> ids, int limit, std::string_view salt) const;
    // Opens the read ahead in `slot` from `m` (a match of find_ahead with a snapshot). -1: not opened (with *error
    // only after a GPU error).
    int open_ahead(int slot, std::span<const int32_t> ids, const Match& m, std::string* error, std::string_view salt);
    bool entry_free() const;   // a pool entry no one holds
    // Before a new read ahead of `ids`: drops the idle read-ahead conversations it goes past (older turns of the same
    // conversation, never wanted again), then the oldest beyond `keep`.
    void drop_stale_ahead(std::span<const int32_t> ids, std::string_view salt, int keep);
    void ahead_cancelled() { ++st_.ahead_cancelled; }

    struct Stats {
        int conversations = 0, idle = 0, snapshots_used = 0, snapshots = 0;
        int64_t lookups = 0, hits = 0, tokens_reused = 0, evictions = 0, snapshots_taken = 0;
        // why (issue #6, 2026-12-20): hits that continued an idle conversation in place / that branched off one (the
        // source stays as it was); evictions for a snapshot entry / for KV pages, and of those, conversations a later
        // request had branched off (older versions of a conversation that went on); older snapshots a conversation let
        // go (its limit, or a full pool with nothing idle to evict)
        int64_t takeovers = 0, forks = 0, evictions_snapshots = 0, evictions_pages = 0, evictions_branched = 0;
        int64_t snapshots_thinned = 0;
        // entries a full pool took from idle conversations instead of evicting one (snap_victim.h; lever 35)
        int64_t snapshots_dropped = 0;
        // lever 84: end entries kept (a read's end, Conv::end), hits that resumed from one, end saves the slot's state
        // left impossible (not at a read's end, or its first window stored S), reads no entry could be found for, end
        // entries a full pool took back
        int64_t ends_taken = 0, ends_used = 0, ends_skipped = 0, ends_no_entry = 0, ends_dropped = 0;
        // lever 47: requests that left the conversation they continue before its end (find's div), the tokens read
        // again for it, and the newest one's positions
        int64_t divergences = 0, divergence_tokens_lost = 0;
        int divergence_last_at = -1, divergence_last_ideal = -1;
        // lever 54: reads ahead kept and the tokens they read; requests that resumed from one and the tokens of it
        // they did not read; reads ahead a request stopped; read-ahead conversations dropped unused (a later turn
        // went past them, the cap, or room for a request)
        int64_t ahead_reads = 0, ahead_tokens = 0, ahead_hits = 0, ahead_used = 0, ahead_cancelled = 0;
        int64_t ahead_dropped = 0;
        double save_ms = 0, restore_ms = 0;   // totals
        // host tier: conversations kept there now and the blocks they use; copies out (evictions that kept the
        // conversation), copies back, conversations dropped from it (its LRU) or too large for it; bytes and the
        // time from queueing a restore to seeing it done (host clock, the copies run beside the rounds)
        int host_conversations = 0, host_blocks_used = 0, host_blocks = 0;
        int64_t host_saves = 0, host_restores = 0, host_drops = 0, host_too_large = 0;
        double host_out_gb = 0, host_in_gb = 0, host_restore_ms = 0, host_wait_ms = 0;
        // disk store: conversations read back from it (whole files, and parts of one), files it refused when read
        // (damaged: deleted), bytes and time of the reads
        int64_t disk_loads = 0, disk_partial = 0, disk_failed = 0;
        double disk_gb = 0, disk_ms = 0;
    };
    Stats stats() const;

private:
    struct Conv {
        bool used = false, live = false;
        int slot = -1;
        std::vector<int32_t> tokens;                // live: the request's prompt; idle: the committed ids
        int prompt = 0;                             // its last request's prompt length (lever 47)
        std::vector<int> pages;                     // idle only: references held by the cache
        std::vector<std::pair<int, int>> snaps;     // (position, pool entry), ascending
        uint64_t stamp = 0;
        std::string salt;                           // cache_salt of its requests (empty: none)
        bool branched = false;                      // a request branched off it: evicted first (lru), Stats
        bool whole = false;                         // its last turn continued it as a whole (takeover): its client
                                                    // sends replies back as written (snap_victim.h)
        bool superseded = false;                    // a request branched off it at its resume point or later: an
                                                    // older version of a conversation that went on (alloc_snap)
        bool ahead = false;                         // a read ahead no request has taken over yet (open_ahead)
        int ahead_from = 0;                         // where its read began (the fork point)
        // lever 84: the end entry (position, pool entry; -1: none) and the one a running request is writing
        int end_pos = 0, end_e = -1;
        int pend_pos = 0, pend_e = -1;
    };
    int new_conv();
    bool save(int conv, int pos, bool staged, std::string* error);
    int alloc_snap(int keep_conv);
    bool drop_ahead(int except);   // the oldest idle read ahead other than `except`; false: none
    // one entry of an idle conversation back to the pool, of snap_victim.h's ranks up to max_rank
    bool drop_idle_snap(int except, int max_rank);
    // lever 84: an idle conversation's end entry back to the pool (one it holds alone first, then the least recently
    // used); false: none. alloc_end: an entry for conversation c's end from the cheap steps of alloc_snap's order only
    // (never an idle conversation's newest two entries, a whole conversation, a wait or c's own); -1: none
    bool drop_idle_end(int except);
    int alloc_end(int c);
    void release_end(Conv& v);
    void release_snap(int e);
    void evict(int c);
    // wait: with the host tier, 1 waits until the evicted conversation's snapshot entries are free, 2 its pages too.
    // for_snap: the room is for a snapshot entry, not KV pages (Stats); superseded_only: only an older version of a
    // conversation that went on (Conv::superseded)
    bool evict_lru(int except, int wait = 2, bool for_snap = false, bool superseded_only = false);
    int lru(int except, bool superseded_only = false) const;
    // find() without the stats; parent, parent_lcp: the idle conversation with the longest common prefix (the newest
    // of equals) and that prefix, -1 / 0 without one
    Match find_gpu(std::span<const int32_t> ids, int limit, std::string_view salt, int* parent = nullptr,
                   int* parent_lcp = nullptr) const;

    // host tier
    struct HostSnap {
        int pos = 0;
        SnapshotInfo info;
        std::vector<int> blocks;
    };
    struct HostConv {
        bool used = false;
        std::vector<int32_t> tokens;     // the committed ids, as the idle conversation had them
        int prompt = 0;                  // Conv::prompt
        std::vector<int> blocks;         // its KV pages (positions 0, 256, ..)
        std::vector<HostSnap> snaps;     // ascending
        uint64_t stamp = 0;              // the idle conversation's stamp (LRU across both tiers)
        std::string salt;                // the idle conversation's cache_salt
    };
    // GPU pages and snapshot entries a copy out still reads: released (the cache's references) once its fence is done
    struct Drain {
        uint64_t fence = 0;
        std::vector<int> pages, entries;
    };
    // The copy back in flight (one at a time): the pages and entries it fills, then the idle conversation they become
    struct Restore {
        int host = -1;
        uint64_t fence = 0;
        std::vector<int> pages;
        std::vector<std::pair<int, int>> snaps;   // (position, entry)
        std::chrono::steady_clock::time_point start;
    };
    bool evict_host(int c, uint64_t* fence_snaps, uint64_t* fence_pages, std::string* error);
    bool collect(bool restore, std::string* error);
    bool wait_fence(uint64_t fence, std::string* error, bool restore = false);
    std::vector<int> host_alloc(int n);
    void host_free(int h);
    int coming_pages() const;
    int free_entries() const;
    // disk store (cache_disk.cpp): the latest restart point a stored conversation gives this prompt (0: none); the
    // stored conversation that would restart it later than `floor` read into the host tier (*h, *pos: that host
    // conversation and its restart point, untouched when none is read); one host conversation to a file
    int disk_restart(std::span<const int32_t> ids, int limit, std::string_view salt, int* which = nullptr) const;
    bool disk_take(std::span<const int32_t> ids, int limit, std::string_view salt, int floor, int* h, int* pos,
                   std::string* error);
    bool disk_write(const HostConv& v, uint64_t stamp, std::string* error);

    Core& core_;
    int max_snaps_;
    std::vector<Conv> convs_;
    std::vector<int> snap_ref_;
    uint64_t clock_ = 0;
    mutable Stats st_{};
    bool host_on_ = false;
    bool host_wait_ = true;          // host_waits()
    std::vector<HostConv> host_;
    std::vector<int> host_free_;     // free blocks
    std::vector<Drain> drains_;      // fence order
    Restore restore_;
    DiskStore* disk_ = nullptr;
};

}  // namespace fp4::engine
