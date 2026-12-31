// cache.cpp - the conversation cache (cache.h).
#include "cache.h"

#include <algorithm>

namespace fake_full {

namespace {
size_t common(std::span<const int32_t> a, std::span<const int32_t> b) {
    return static_cast<size_t>(std::ranges::mismatch(a, b).in1 - a.begin());
}
constexpr size_t kToken = sizeof(int32_t);
}  // namespace

size_t ConversationCache::find(std::string_view salt, std::span<const int32_t> keys, size_t most) {
    size_t best = 0;
    for (const Conversation& c : kept_)
        if (c.salt == salt) best = std::max(best, common(keys, c.keys));
    best = std::min(best, most);
    ++lookups, hits += best > 0, tokens_reused += static_cast<int64_t>(best);
    return best;
}

void ConversationCache::keep(std::string_view salt, std::vector<int32_t> keys) {
    std::erase_if(kept_, [&](const Conversation& c) {
        if (c.salt != salt || common(keys, c.keys) != c.keys.size()) return false;
        used_ -= c.keys.size() * kToken;
        return true;
    });
    used_ += keys.size() * kToken;
    kept_.push_front({std::string(salt), std::move(keys)});
    if (used_ > room_) trim(used_ - room_ + kToken - 1);
}

uint64_t ConversationCache::trim(uint64_t bytes) {
    // The front of a conversation is worth keeping without its end, so the last one to go may only be shortened.
    uint64_t left = bytes / kToken;
    while (left > 0 && !kept_.empty()) {
        std::vector<int32_t>& keys = kept_.back().keys;
        const size_t n = std::min<uint64_t>(left, keys.size());
        keys.resize(keys.size() - n);
        used_ -= n * kToken, left -= n;
        if (keys.empty()) kept_.pop_back(), ++evictions;
    }
    return (bytes / kToken - left) * kToken;
}

}  // namespace fake_full
