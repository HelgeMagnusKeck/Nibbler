// vocabulary.cpp - reading a front's tokens and building their trie (vocabulary.h).
#include "server/grammar/vocabulary.h"

#include <algorithm>

#include "sdk/text/hash.h"

namespace nibbler::grammar {

Result<std::shared_ptr<const Vocabulary>> Vocabulary::make(const Front& front) {
    const int32_t n = front.facts().vocab;
    // the masks pack an id into 24 bits beside a count (gbnf_mask.cpp)
    if (n <= 0 || n >= 1 << 24) return fail(Fault::broken, "a vocabulary of {} tokens cannot be held to a grammar", n);
    std::shared_ptr<Vocabulary> v(new Vocabulary);
    const size_t words = (static_cast<size_t>(n) + 31) / 32;
    v->offset_.reserve(static_cast<size_t>(n) + 1);
    v->offset_.push_back(0);
    v->control_.assign(words, 0u);
    v->text_.assign(words, 0u);
    constexpr uint64_t kPrime = 0x9E3779B97F4A7C15ull;
    uint64_t h = static_cast<uint64_t>(n) * kPrime;
    for (int32_t id = 0; id < n; ++id) {
        const std::string_view b = front.token_bytes(id);
        const bool control = front.special(id);
        v->bytes_ += b;
        v->offset_.push_back(static_cast<uint32_t>(v->bytes_.size()));
        const uint32_t bit = 1u << (id & 31);
        if (control) v->control_[static_cast<uint32_t>(id) >> 5] |= bit;
        else if (!b.empty() && b.size() <= kMaxTokenBytes) v->text_[static_cast<uint32_t>(id) >> 5] |= bit, ++v->text_count_;
        h = (h ^ text::detail::hash_bytes(reinterpret_cast<const uint8_t*>(b.data()), b.size()) ^ (control ? 1u : 0u)) * kPrime;
        h ^= h >> 32;
    }
    v->fingerprint_ = h;
    v->build_trie();
    return v;
}

void Vocabulary::build_trie() {
    std::vector<int32_t> order;
    order.reserve(text_count_);
    size_t total = 0;
    for (int32_t id = 0; id < size(); ++id)
        if (is_text(id)) order.push_back(id), total += bytes(id).size();
    // compared as unsigned bytes, a token before the longer ones it begins
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const int c = bytes(a).compare(bytes(b));
        return c < 0 || (c == 0 && a < b);
    });
    Trie& t = trie_;
    for (auto* v : {&t.byte, &t.depth}) v->reserve(total);
    t.end.reserve(total), t.id.reserve(total);
    std::vector<uint32_t> open;   // the nodes on the path to the current one, by depth
    const auto close_to = [&](size_t depth) {
        while (open.size() > depth) {
            t.end[open.back()] = static_cast<uint32_t>(t.byte.size());
            open.pop_back();
        }
    };
    std::string_view prev;
    for (const int32_t id : order) {
        const std::string_view b = bytes(id);
        size_t common = 0;
        const size_t limit = std::min(b.size(), prev.size());
        while (common < limit && b[common] == prev[common]) ++common;
        if (common == b.size()) --common;   // the same bytes again: a node of its own beside the last
        close_to(common);
        for (size_t d = common; d < b.size(); ++d) {
            open.push_back(static_cast<uint32_t>(t.byte.size()));
            t.byte.push_back(static_cast<uint8_t>(b[d]));
            t.depth.push_back(static_cast<uint8_t>(d + 1));
            t.end.push_back(0);
            t.id.push_back(d + 1 == b.size() ? id : -1);
        }
        t.max_len = std::max(t.max_len, b.size());
        prev = b;
    }
    close_to(0);
    for (auto* v : {&t.byte, &t.depth}) v->shrink_to_fit();
    t.end.shrink_to_fit(), t.id.shrink_to_fit();
    for (uint32_t i = 0; i < t.byte.size(); i = t.end[i]) t.first_nodes[t.byte[i]] += t.end[i] - i;
}

}  // namespace nibbler::grammar
