// bpe.h - the byte-pair encoding of tokenizers whose merges are ordered by token id (tiktoken's rule): one piece of
// text to token ids. How a text is cut into pieces is the model's own rule and stays in its kernel.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace nibbler::text {

// One vocabulary with its merges. Made once, then used by any number of threads at the same time.
class BytePairs {
public:
    static constexpr size_t kMaxTokens = (size_t{1} << 24) - 1;

    // Builds the table of a vocabulary: token i is bytes[offset[i] .. offset[i + 1]), at most 255 bytes; an empty one
    // is never produced. `bytes` and `offset` are used, not copied: they must stay where they are as long as this
    // object is used. False, with the reason in *error, if two tokens are equal or a single byte is no token.
    bool build(const char* bytes, std::span<const uint32_t> offset, std::string* error);

    // Appends the tokens of one piece. Any thread, several at once.
    void encode(const uint8_t* piece, size_t size, std::vector<int32_t>& out) const;

    // The token with exactly these bytes, or -1.
    int32_t find(const uint8_t* bytes, size_t size) const;

    size_t longest() const { return max_len_; }   // bytes of the longest token

private:
    struct Slot {
        uint32_t tag;    // low 32 bits of the hash
        uint32_t info;   // id | length << 24; 0: empty
    };
    int32_t lookup(const uint8_t* p, size_t n, uint64_t hash) const;
    void merge_short(const uint8_t* p, size_t n, std::vector<int32_t>& out) const;
    void merge_long(const uint8_t* p, size_t n, std::vector<int32_t>& out) const;

    const uint8_t* blob_ = nullptr;
    const uint32_t* offset_ = nullptr;
    std::vector<Slot> slots_;        // bytes -> id, open addressing
    uint32_t slot_mask_ = 0;
    uint32_t vocabulary_ = 0;        // this table's number in the per-thread cache of merged pieces
    size_t max_len_ = 0;
    int32_t byte_id_[256] = {};
};

}  // namespace nibbler::text
