// cache.cpp - the conversation cache of design A17: matching, resume (fork or takeover), snapshots, LRU eviction.
#include "src/engine/cache.h"

#include <algorithm>
#include <chrono>

namespace fp4::engine {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

int common_prefix(std::span<const int32_t> a, std::span<const int32_t> b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int>(i);
}

}  // namespace

ConvCache::ConvCache(Core& core, int max_snaps) : core_(core), max_snaps_(std::max(2, max_snaps)) {
    snap_ref_.assign(static_cast<size_t>(std::max(0, core_.snapshot_count())), 0);
}

int ConvCache::new_conv() {
    for (size_t i = 0; i < convs_.size(); ++i)
        if (!convs_[i].used) {
            convs_[i] = Conv{};
            convs_[i].used = true;
            return static_cast<int>(i);
        }
    convs_.push_back(Conv{});
    convs_.back().used = true;
    return static_cast<int>(convs_.size()) - 1;
}

ConvCache::Match ConvCache::find(std::span<const int32_t> ids, int limit) const {
    Match best;
    if (!enabled()) return best;
    ++st_.lookups;
    for (size_t c = 0; c < convs_.size(); ++c) {
        const Conv& v = convs_[c];
        if (!v.used || v.snaps.empty()) continue;
        const int lcp = common_prefix(ids, v.tokens);
        int upto = std::min(lcp, limit);
        if (v.live) upto = std::min(upto, core_.position(v.slot));
        int pos = -1, snap = -1;
        for (const auto& [p, e] : v.snaps)
            if (p <= upto && p > pos) pos = p, snap = e;
        if (snap < 0 || pos <= 0) continue;
        const bool takeover = !v.live && lcp == static_cast<int>(v.tokens.size());
        if (pos > best.pos || (pos == best.pos && takeover && !best.takeover))
            best = Match{static_cast<int>(c), pos, snap, lcp, takeover};
    }
    if (best.conv >= 0) ++st_.hits, st_.tokens_reused += best.pos;
    return best;
}

int ConvCache::open(int slot, std::span<const int32_t> ids, const Match& m, std::string* error) {
    if (m.conv < 0 || !enabled()) {
        if (!core_.reset(slot, error)) return -1;
        if (!enabled()) return -2;   // no cache: nothing to track
        const int c = new_conv();
        Conv& v = convs_[static_cast<size_t>(c)];
        v.live = true, v.slot = slot, v.stamp = ++clock_;
        v.tokens.assign(ids.begin(), ids.end());
        return c;
    }
    const auto t0 = Clock::now();
    Conv& src = convs_[static_cast<size_t>(m.conv)];
    const int need = (m.pos + 255) / 256;
    // Core::resume copies a partly filled shared page into a fresh one: make room for it first (idle conversations
    // go, never the source); without this a full pool failed the request (the speed test after a 128K read, int16)
    if (m.pos % 256)
        while (core_.kv_free_pages() < 1 && evict_lru(m.conv)) {}
    if (m.takeover) {
        // the request continues this idle conversation: its pages move to the slot, later snapshots are dropped
        std::vector<int> pages = std::move(src.pages);
        src.pages.clear();
        // the cache matches image cells by their keys (mrope.h media_key); the Core's history holds the pad ids
        const bool ok = core_.resume(slot, m.snap, media_unkeyed(src.tokens), pages, true, error);
        std::vector<std::pair<int, int>> keep;
        for (const auto& s : src.snaps)
            if (s.first <= m.pos) keep.push_back(s);
            else release_snap(s.second);
        src.snaps = std::move(keep);
        if (!ok) {   // the pages were consumed by the slot (released with it); forget the rest
            for (const auto& s : src.snaps) release_snap(s.second);
            src = Conv{};
            return -1;
        }
        src.live = true, src.slot = slot, src.stamp = ++clock_;
        src.tokens.assign(ids.begin(), ids.end());
        st_.restore_ms += ms_since(t0);
        return m.conv;
    }
    // fork: share the full pages below the restart point, the partly filled one is copied by Core::resume
    std::vector<int> pages;
    if (src.live) {
        const std::span<const int> sp = core_.slot_pages(src.slot);
        pages.assign(sp.begin(), sp.begin() + std::min<size_t>(sp.size(), static_cast<size_t>(need)));
    } else {
        pages.assign(src.pages.begin(), src.pages.begin() + std::min<size_t>(src.pages.size(), static_cast<size_t>(need)));
    }
    const std::vector<int32_t> history = media_unkeyed(
        std::span<const int32_t>(src.tokens).first(std::min<size_t>(src.tokens.size(), static_cast<size_t>(m.pos))));
    std::vector<std::pair<int, int>> inherit;
    for (const auto& s : src.snaps)
        if (s.first <= m.pos) inherit.push_back(s);
    src.stamp = ++clock_;
    if (!core_.resume(slot, m.snap, history, pages, false, error)) return -1;
    const int c = new_conv();
    Conv& v = convs_[static_cast<size_t>(c)];
    v.live = true, v.slot = slot, v.stamp = ++clock_;
    v.tokens.assign(ids.begin(), ids.end());
    v.snaps = std::move(inherit);
    for (const auto& s : v.snaps) ++snap_ref_[static_cast<size_t>(s.second)];
    st_.restore_ms += ms_since(t0);
    return c;
}

void ConvCache::release_snap(int e) {
    if (e >= 0 && e < static_cast<int>(snap_ref_.size()) && snap_ref_[static_cast<size_t>(e)] > 0) --snap_ref_[static_cast<size_t>(e)];
}

void ConvCache::evict(int c) {
    Conv& v = convs_[static_cast<size_t>(c)];
    core_.release_pages(v.pages);
    for (const auto& s : v.snaps) release_snap(s.second);
    v = Conv{};
    ++st_.evictions;
}

bool ConvCache::evict_lru(int except) {
    int best = -1;
    for (size_t i = 0; i < convs_.size(); ++i) {
        const Conv& v = convs_[i];
        if (!v.used || v.live || static_cast<int>(i) == except) continue;
        if (best < 0 || v.stamp < convs_[static_cast<size_t>(best)].stamp) best = static_cast<int>(i);
    }
    if (best < 0) return false;
    evict(best);
    return true;
}

// A free pool entry with one reference: evicts idle conversations first, then thins the asking conversation.
int ConvCache::alloc_snap(int keep_conv) {
    for (;;) {
        for (size_t e = 0; e < snap_ref_.size(); ++e)
            if (snap_ref_[e] == 0) {
                snap_ref_[e] = 1;
                return static_cast<int>(e);
            }
        if (evict_lru(keep_conv)) continue;
        Conv& v = convs_[static_cast<size_t>(keep_conv)];
        if (v.snaps.size() < 2) return -1;
        release_snap(v.snaps[1].second);   // keep the root and the newest
        v.snaps.erase(v.snaps.begin() + 1);
    }
}

bool ConvCache::snapshot(int conv, std::string* error) {
    if (!enabled() || conv < 0) return true;
    Conv& v = convs_[static_cast<size_t>(conv)];
    const int pos = core_.position(v.slot);
    if (pos <= 0 || (!v.snaps.empty() && v.snaps.back().first >= pos)) return true;
    if (static_cast<int>(v.snaps.size()) >= max_snaps_) {   // keep the root and the newest ones
        release_snap(v.snaps[1].second);
        v.snaps.erase(v.snaps.begin() + 1);
    }
    const int e = alloc_snap(conv);
    if (e < 0) return true;
    const auto t0 = Clock::now();
    if (!core_.snapshot_save(v.slot, e, error)) {
        release_snap(e);
        return false;
    }
    st_.save_ms += ms_since(t0);
    ++st_.snapshots_taken;
    v.snaps.emplace_back(pos, e);
    return true;
}

bool ConvCache::close(int conv, std::span<const int32_t> committed, bool consistent, std::string* error) {
    if (!enabled() || conv < 0) return true;
    Conv& v0 = convs_[static_cast<size_t>(conv)];
    const int pos = core_.position(v0.slot);
    bool ok = true;
    if (consistent && static_cast<int>(committed.size()) >= pos) ok = snapshot(conv, error);
    Conv& v = convs_[static_cast<size_t>(conv)];
    const int len = consistent && static_cast<int>(committed.size()) >= pos ? pos : (v.snaps.empty() ? 0 : v.snaps.back().first);
    if (!ok || v.snaps.empty() || len <= 0) {
        drop(conv);
        return ok;
    }
    if (consistent && static_cast<int>(committed.size()) >= pos) v.tokens.assign(committed.begin(), committed.begin() + len);
    else v.tokens.resize(std::min(v.tokens.size(), static_cast<size_t>(len)));
    const std::span<const int> sp = core_.slot_pages(v.slot);
    v.pages.assign(sp.begin(), sp.begin() + std::min<size_t>(sp.size(), static_cast<size_t>((len + 255) / 256)));
    core_.retain_pages(v.pages);
    v.live = false, v.slot = -1, v.stamp = ++clock_;
    return true;
}

void ConvCache::drop(int conv) {
    if (conv < 0 || conv >= static_cast<int>(convs_.size()) || !convs_[static_cast<size_t>(conv)].used) return;
    Conv& v = convs_[static_cast<size_t>(conv)];
    core_.release_pages(v.pages);
    for (const auto& s : v.snaps) release_snap(s.second);
    v = Conv{};
}

bool ConvCache::make_room(int pages) {
    while (core_.kv_free_pages() < pages)
        if (!evict_lru(-1)) return false;
    return true;
}

ConvCache::Stats ConvCache::stats() const {
    Stats s = st_;
    s.conversations = s.idle = s.snapshots_used = 0;
    for (const Conv& v : convs_)
        if (v.used) ++s.conversations, s.idle += v.live ? 0 : 1;
    for (int r : snap_ref_) s.snapshots_used += r > 0;
    s.snapshots = static_cast<int>(snap_ref_.size());
    return s;
}

}  // namespace fp4::engine
