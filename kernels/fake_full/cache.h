// cache.h - the conversation cache: the tokens of earlier requests, so that a prompt that begins like one of them is
// not read again from its start. A real kernel keeps the model's state for these tokens; this one keeps the tokens.
#pragma once

#include <cstdint>
#include <deque>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace fake_full {

// Used with the engine's lock held.
class ConversationCache {
public:
    explicit ConversationCache(uint64_t bytes) : room_(bytes) {}
    // How many of the first tokens of `keys` an earlier conversation with this salt has too, `most` at most.
    size_t find(std::string_view salt, std::span<const int32_t> keys, size_t most);
    // Keeps a conversation, in place of those it continues. The oldest go when the room is used up.
    void keep(std::string_view salt, std::vector<int32_t> keys);
    // Gives back up to `bytes`, the oldest conversations first, and returns how much.
    uint64_t trim(uint64_t bytes);
    size_t size() const { return kept_.size(); }

    int64_t lookups = 0, hits = 0, tokens_reused = 0, evictions = 0;

private:
    struct Conversation {
        std::string salt;
        std::vector<int32_t> keys;
    };
    std::deque<Conversation> kept_;   // the newest first
    uint64_t room_, used_ = 0;        // bytes
};

}  // namespace fake_full
