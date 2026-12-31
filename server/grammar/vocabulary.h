// vocabulary.h - a model's tokens as the grammars need them: their bytes, which of them are control tokens, and the
// text tokens as a trie. Made once for a loaded front and shared by every grammar compiled for it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/kernel.h"

namespace nibbler::grammar {

// The text tokens in depth-first order. Node i is a prefix of depth[i] bytes whose last byte is byte[i]; its subtree
// ends before node end[i]; id[i] is the token whose bytes are exactly this prefix, or -1. Of several tokens with the
// same bytes the last carries the subtree and the others stand before it as leaves of their own. A walk steps each
// shared prefix once and skips a subtree as soon as its prefix is dead.
struct Trie {
    std::vector<uint8_t> byte, depth;
    std::vector<uint32_t> end;
    std::vector<int32_t> id;
    size_t max_len = 0;               // the longest token
    uint32_t first_nodes[256] = {};   // nodes under each first byte: what a walk costs at most when it reads that byte
};

// Immutable; any thread. It keeps its own copy of the bytes, so grammars that hold it stay valid after the front is
// gone, and fit the next front of the same model.
class Vocabulary {
public:
    static constexpr size_t kMaxTokenBytes = 255;   // a longer token is never allowed by a grammar

    // About 50 ms for a quarter of a million tokens. An error when the vocabulary is empty or has 2^24 tokens or more.
    static Result<std::shared_ptr<const Vocabulary>> make(const Front& front);

    int32_t size() const { return static_cast<int32_t>(offset_.size() - 1); }   // ids are 0 .. size() - 1
    size_t words() const { return text_.size(); }   // of a mask with one bit per id: bit (id & 31) of word (id >> 5)
    // What a token stands for; a control token's name. Empty outside the vocabulary.
    std::string_view bytes(int32_t id) const {
        if (id < 0 || id >= size()) return {};
        const auto i = static_cast<size_t>(id);
        return std::string_view(bytes_).substr(offset_[i], offset_[i + 1] - offset_[i]);
    }
    bool is_control(int32_t id) const { return id >= 0 && id < size() && has(control_, id); }
    // A token that text can match: no control token, 1 to kMaxTokenBytes bytes.
    bool is_text(int32_t id) const { return id >= 0 && id < size() && has(text_, id); }
    std::span<const uint32_t> text_mask() const { return text_; }
    size_t text_tokens() const { return text_count_; }
    const Trie& trie() const { return trie_; }
    // Equal for vocabularies with the same tokens under the same ids.
    uint64_t fingerprint() const { return fingerprint_; }

private:
    Vocabulary() = default;
    static bool has(const std::vector<uint32_t>& bits, int32_t id) {
        return (bits[static_cast<uint32_t>(id) >> 5] >> (id & 31)) & 1u;
    }
    void build_trie();

    std::string bytes_;
    std::vector<uint32_t> offset_;
    std::vector<uint32_t> control_, text_;   // one bit per id
    size_t text_count_ = 0;
    Trie trie_;
    uint64_t fingerprint_ = 0;
};

}  // namespace nibbler::grammar
