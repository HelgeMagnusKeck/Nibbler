// gbnf_state.cpp - a request's walk through a compiled grammar (gbnf_state.h): the set of configurations after the
// tokens so far, a ring of the last kMaxRollback + 1 sets for rollback, and fill(), which ORs the precomputed masks of
// the configurations' nodes and checks only the stack-dependent tokens against the real stacks. The last few fills are
// cached by their configuration set: inside a JSON string every row has the same one.
#include "server/grammar/gbnf_state.h"

#include <algorithm>
#include <bit>
#include <cstring>

#include "server/grammar/gbnf.h"
#include "server/grammar/gbnf_expand.h"

namespace nibbler::grammar::gbnf {

namespace {

constexpr int kRing = kMaxRollback + 2;   // one spare: a failed accept writes the slot after the head
constexpr int kCache = 4;
constexpr size_t kListMax = 8192;         // a fill result of up to this many ids is kept as a list

inline void set_bit(uint32_t* w, int32_t id) { w[static_cast<uint32_t>(id) >> 5] |= 1u << (id & 31); }

// w = (or |=) every id of `text` that is not in the ascending list `ids`.
template <bool kOr>
void complement(uint32_t* w, const uint32_t* ids, uint32_t n, std::span<const uint32_t> text) {
    uint32_t j = 0;
    for (size_t wi = 0; wi < text.size(); ++wi) {
        uint32_t rej = 0;
        while (j < n && (ids[j] >> 5) == wi) rej |= 1u << (ids[j++] & 31);
        if constexpr (kOr) w[wi] |= text[wi] & ~rej;
        else w[wi] = text[wi] & ~rej;
    }
}

class Matcher final : public GrammarState {
public:
    explicit Matcher(std::shared_ptr<const Compiled> p)
        : p_(std::move(p)), m_(p_->m), k_(p_->masks), vocab_(*p_->vocabulary), words_(vocab_.words()) {
        fr_.reset(1);
        const size_t depth = vocab_.trie().max_len + 2;
        lv_.resize(depth);
        lend_.assign(depth, 0);
        bool end = false;
        vis_.clear();
        auto bottom = [&](int32_t, int32_t, std::vector<Cfg>&) { end = true; };
        expand(m_, Cfg{m_.rule_start[static_cast<size_t>(m_.root)], 0}, fr_, vis_, work_, ring_[0].cfg, bottom);
        std::sort(ring_[0].cfg.begin(), ring_[0].cfg.end());
        ring_[0].end = end;
    }

    bool accept(int32_t id) override {
        const Entry& cur = ring_[head_];
        Entry& nx = ring_[(head_ + 1) % kRing];
        bool end = false;
        if (vocab_.is_control(id)) {
            nx.cfg.clear();
            vis_.clear();
            auto bottom = [&](int32_t, int32_t, std::vector<Cfg>&) { end = true; };
            for (const Cfg c : cur.cfg) {
                const size_t n = static_cast<size_t>(c.node);
                for (uint32_t e = m_.spec_at[n]; e < m_.spec_at[n + 1]; ++e)
                    if (m_.specs[e].arg == id) expand(m_, Cfg{m_.specs[e].node, c.below}, fr_, vis_, work_, nx.cfg, bottom);
            }
            if (nx.cfg.empty() && !end) return false;
        } else if (vocab_.is_text(id)) {
            if (!step_bytes(vocab_.bytes(id), cur.cfg, nx.cfg, end)) return false;
        } else {
            return false;
        }
        std::sort(nx.cfg.begin(), nx.cfg.end());
        nx.end = end;
        head_ = (head_ + 1) % kRing;
        avail_ = std::min(avail_ + 1, kRing - 1);
        return true;
    }

    void rollback(int32_t n) override {
        n = std::clamp(n, 0, avail_);
        avail_ -= n;
        head_ = (head_ - n + kRing) % kRing;
    }

    bool done() const override { return ring_[head_].cfg.empty() && ring_[head_].end; }

    int32_t fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int32_t list_cap) override {
        const std::vector<Cfg>& cfg = ring_[head_].cfg;
        if (cfg.empty()) {
            list.clear();
            return 0;
        }
        ++tick_;
        Fill* f = nullptr;
        for (Fill& c : cache_)
            if (c.valid && c.key == cfg) {
                f = &c;
                break;
            }
        if (!f) {
            f = &cache_[0];
            for (Fill& c : cache_)
                if (!c.valid || c.used < f->used) f = &c;
            compute(cfg, *f);
        }
        f->used = tick_;
        return emit(*f, bits, list, list_cap);
    }

private:
    struct Entry {
        std::vector<Cfg> cfg;   // sorted
        bool end = false;       // the root may have ended here
    };
    // One fill result: a list (ascending) or a bitset, and how many ids it allows.
    struct Fill {
        std::vector<Cfg> key;
        bool valid = false, is_list = false, exact = false;
        uint32_t count = 0;     // exact: the ids allowed; else a lower bound
        std::vector<int32_t> list;
        std::vector<uint32_t> bits;
        uint64_t used = 0;
    };

    // Reads bytes from `from`; false when no configuration survives them (and the root cannot end there).
    bool step_bytes(std::string_view b, const std::vector<Cfg>& from, std::vector<Cfg>& out, bool& end) {
        const std::vector<Cfg>* src = &from;
        auto bottom = [&](int32_t, int32_t, std::vector<Cfg>&) { end = true; };
        for (size_t i = 0; i < b.size(); ++i) {
            std::vector<Cfg>& dst = i + 1 == b.size() ? out : (i & 1 ? b_ : a_);
            dst.clear();
            vis_.clear();
            end = false;
            const auto c = static_cast<uint8_t>(b[i]);
            for (const Cfg x : *src) {
                const int32_t t = m_.step(x.node, c);
                if (t >= 0) expand(m_, Cfg{t, x.below}, fr_, vis_, work_, dst, bottom);
            }
            if (dst.empty()) return i + 1 == b.size() && end;
            src = &dst;
        }
        return true;
    }

    // Calls ok(id) for every token of `ids` (byte order) that the configuration c can read to its end. Tokens next to
    // each other share their common prefix's steps.
    template <class Ok>
    void check(Cfg c, const int32_t* ids, uint32_t n, Ok&& ok) {
        lv_[0].assign(1, c);
        lend_[0] = 0;
        size_t valid = 0;
        std::string_view prev;
        bool end = false;
        auto bottom = [&](int32_t, int32_t, std::vector<Cfg>&) { end = true; };
        for (uint32_t k = 0; k < n; ++k) {
            const std::string_view b = vocab_.bytes(ids[k]);
            size_t d = 0;
            const size_t lim = std::min({b.size(), prev.size(), valid});
            while (d < lim && b[d] == prev[d]) ++d;
            bool dead = false;
            while (d < b.size()) {
                std::vector<Cfg>& dst = lv_[d + 1];
                dst.clear();
                vis_.clear();
                end = false;
                const auto byte = static_cast<uint8_t>(b[d]);
                for (const Cfg x : lv_[d]) {
                    const int32_t t = m_.step(x.node, byte);
                    if (t >= 0) expand(m_, Cfg{t, x.below}, fr_, vis_, work_, dst, bottom);
                }
                lend_[d + 1] = end;
                ++d;
                if (dst.empty()) {
                    dead = d < b.size() || !end;
                    break;
                }
            }
            valid = d;
            prev = b;
            if (!dead && d == b.size() && (!lv_[d].empty() || lend_[d])) ok(ids[k]);
        }
    }

    // Iterations a configuration in a loop's body may still begin after the one it is in; at least nm.up_max: the
    // node's mask as it is.
    uint32_t left(Cfg c, const NodeMask& nm) const {
        if (nm.up_len == 0 || c.below < fr_.reserved()) return nm.up_max;
        const int32_t to = fr_.node(c.below);
        if (to > kLoopEdge) return nm.up_max;
        int32_t j, count;
        m_.loop_of_frame(to, j, count);
        const Loop& l = m_.loops[static_cast<size_t>(j)];
        if (l.max < 0) return nm.up_max;
        return static_cast<uint32_t>(std::min<int64_t>(l.max - 1 - count, nm.up_max));
    }

    // w = (or |=) the mask nm.
    void put(uint32_t* w, const NodeMask& nm, bool first) {
        const uint32_t* d = k_.pool.data() + nm.off;
        switch (nm.kind) {
            case NodeMask::kBits:
                if (first) std::memcpy(w, d, words_ * sizeof(uint32_t));
                else
                    for (size_t i = 0; i < words_; ++i) w[i] |= d[i];
                break;
            case NodeMask::kAccept:
                if (first) std::memset(w, 0, words_ * sizeof(uint32_t));
                for (uint32_t i = 0; i < nm.len; ++i) set_bit(w, static_cast<int32_t>(d[i]));
                break;
            case NodeMask::kReject:
                if (first) complement<false>(w, d, nm.len, vocab_.text_mask());
                else complement<true>(w, d, nm.len, vocab_.text_mask());
                break;
            case NodeMask::kDelta: {
                if (scratch_.empty()) scratch_.resize(words_);
                uint32_t* s = first ? w : scratch_.data();
                put(s, k_.masks[static_cast<size_t>(nm.base)], true);
                for (uint32_t i = 0; i < nm.len; ++i) s[d[i] >> 5] ^= 1u << (d[i] & 31);
                if (!first)
                    for (size_t i = 0; i < words_; ++i) w[i] |= s[i];
                break;
            }
        }
    }

    // w = (or |=) the tokens of a loop body's node with `r` iterations left: those that need nothing and those that
    // need at most r, built from whichever side is shorter.
    void put_left(uint32_t* w, const NodeMask& nm, uint32_t r, bool first) {
        const uint32_t cut = k_.up_count(nm, r);   // the tokens that need at most r
        uint32_t* s = first ? w : left_.data();
        if (cut <= nm.up_len - cut) {
            put(s, k_.masks[static_cast<size_t>(nm.cf)], true);
            for (uint32_t g = 1; g <= r; ++g) k_.up_ids(nm, g, [&](int32_t id) { set_bit(s, id); });
        } else {
            put(s, nm, true);
            for (uint32_t g = r + 1; g <= nm.up_max; ++g)
                k_.up_ids(nm, g, [&](int32_t id) { s[static_cast<uint32_t>(id) >> 5] &= ~(1u << (id & 31)); });
        }
        if (!first)
            for (size_t i = 0; i < words_; ++i) w[i] |= s[i];
    }

    void compute(const std::vector<Cfg>& cfg, Fill& f) {
        f.key = cfg;
        f.valid = true;
        // a short list when every node's mask is a short list (and no loop's count holds tokens back)
        size_t cand = 0;
        bool listable = true;
        for (const Cfg c : cfg) {
            const size_t n = static_cast<size_t>(c.node);
            cand += m_.spec_at[n + 1] - m_.spec_at[n];
            const int32_t mi = k_.of[n];
            if (mi < 0) continue;
            const NodeMask& nm = k_.masks[static_cast<size_t>(mi)];
            if (nm.kind != NodeMask::kAccept || left(c, nm) < nm.up_max) {
                listable = false;
                break;
            }
            cand += nm.count + nm.unc_len;
        }
        if (listable && cand <= kListMax) {
            std::vector<int32_t>& l = f.list;
            l.clear();
            bool extras = cfg.size() > 1;
            for (const Cfg c : cfg) {
                const size_t n = static_cast<size_t>(c.node);
                for (uint32_t e = m_.spec_at[n]; e < m_.spec_at[n + 1]; ++e) l.push_back(m_.specs[e].arg), extras = true;
                const int32_t mi = k_.of[n];
                if (mi < 0) continue;
                const NodeMask& nm = k_.masks[static_cast<size_t>(mi)];
                const uint32_t* ids = k_.pool.data() + nm.off;
                l.insert(l.end(), ids, ids + nm.len);
                if (nm.unc_len) {
                    extras = true;
                    check(c, k_.unc.data() + nm.unc_off, nm.unc_len, [&](int32_t id) { l.push_back(id); });
                }
            }
            if (extras) {   // one node's own list alone is ascending already
                std::sort(l.begin(), l.end());
                l.erase(std::unique(l.begin(), l.end()), l.end());
            }
            f.is_list = true;
            f.exact = true;
            f.count = static_cast<uint32_t>(l.size());
            return;
        }
        f.is_list = false;
        f.exact = false;
        f.count = 0;
        f.bits.resize(words_);
        uint32_t* w = f.bits.data();
        bool first = true;
        for (const Cfg c : cfg) {
            const int32_t mi = k_.of[static_cast<size_t>(c.node)];
            if (mi < 0) continue;
            const NodeMask& nm = k_.masks[static_cast<size_t>(mi)];
            const uint32_t r = left(c, nm);
            if (r < nm.up_max) {
                if (scratch_.empty()) scratch_.resize(words_);
                if (left_.empty()) left_.resize(words_);
                f.count = std::max(f.count, k_.masks[static_cast<size_t>(nm.cf)].count);
                put_left(w, nm, r, first);
            } else {
                f.count = std::max(f.count, nm.count);
                put(w, nm, first);
            }
            first = false;
        }
        if (first) std::memset(w, 0, words_ * sizeof(uint32_t));
        for (const Cfg c : cfg) {
            const size_t n = static_cast<size_t>(c.node);
            for (uint32_t e = m_.spec_at[n]; e < m_.spec_at[n + 1]; ++e) set_bit(w, m_.specs[e].arg);
            const int32_t mi = k_.of[n];
            if (mi < 0) continue;
            const NodeMask& nm = k_.masks[static_cast<size_t>(mi)];
            if (nm.unc_len) check(c, k_.unc.data() + nm.unc_off, nm.unc_len, [&](int32_t id) { set_bit(w, id); });
        }
    }

    int32_t emit(Fill& f, std::span<uint32_t> bits, std::vector<int32_t>& list, int32_t cap) {
        const size_t words = std::min(bits.size(), words_);
        if (f.is_list) {
            if (static_cast<int64_t>(f.list.size()) <= cap) {
                list.assign(f.list.begin(), f.list.end());
                return static_cast<int32_t>(f.list.size());
            }
            std::memset(bits.data(), 0, words * sizeof(uint32_t));
            for (const int32_t id : f.list)
                if ((static_cast<size_t>(id) >> 5) < words) set_bit(bits.data(), id);
            return -1;
        }
        if (!f.exact && cap >= 0 && static_cast<int64_t>(f.count) <= cap) {
            uint32_t c = 0;
            for (const uint32_t x : f.bits) c += static_cast<uint32_t>(std::popcount(x));
            f.count = c;
            f.exact = true;
        }
        if (f.exact && static_cast<int64_t>(f.count) <= cap) {
            list.clear();
            for (size_t i = 0; i < words_; ++i)
                for (uint32_t x = f.bits[i]; x; x &= x - 1)
                    list.push_back(static_cast<int32_t>(i * 32) + std::countr_zero(x));
            return static_cast<int32_t>(list.size());
        }
        std::memcpy(bits.data(), f.bits.data(), words * sizeof(uint32_t));
        return -1;
    }

    std::shared_ptr<const Compiled> p_;
    const Machine& m_;
    const Masks& k_;
    const Vocabulary& vocab_;
    const size_t words_;   // of a mask
    Frames fr_;
    Visited vis_;
    std::vector<Cfg> work_, a_, b_;
    std::vector<uint32_t> scratch_;   // one configuration's mask built apart (a near-copy's)
    std::vector<uint32_t> left_;      // one when a loop's count holds tokens back
    Entry ring_[kRing];
    int head_ = 0, avail_ = 0;
    std::vector<std::vector<Cfg>> lv_;
    std::vector<uint8_t> lend_;
    Fill cache_[kCache];
    uint64_t tick_ = 0;
};

}  // namespace

std::unique_ptr<GrammarState> Compiled::start() const { return std::make_unique<Matcher>(shared_from_this()); }

}  // namespace nibbler::grammar::gbnf
