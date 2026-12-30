// UTF-8 checking for the tokenizer: validation, the replacement of invalid bytes by U+FFFD (the same replacements
// as Python's bytes.decode("utf-8", "replace"): one U+FFFD per maximal invalid subpart) and the state of a decoder that
// is fed bytes in pieces.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace nibbler::text {

// True if the bytes are valid UTF-8 (no overlong forms, no surrogates, nothing above U+10FFFF).
bool utf8_valid(std::string_view bytes);

// Appends `bytes` to `out` with each maximal invalid subpart replaced by U+FFFD (EF BF BD).
void utf8_sanitize(std::string_view bytes, std::string& out);

namespace detail {
// The sequence at s (avail > 0 bytes): kChar with *len its length, kInvalid with *len the bytes of the maximal invalid
// subpart (>= 1), or kIncomplete when all avail bytes are a valid but unfinished start (only if avail < 4).
enum class Seq : std::uint8_t { kChar, kInvalid, kIncomplete };
Seq utf8_sequence(const std::uint8_t* s, std::size_t avail, std::size_t* len);
}  // namespace detail

// Turns a stream of byte strings (the tokens of a reply) into UTF-8 text: holds back the bytes of a character that is
// not complete yet, and writes U+FFFD for bytes that cannot become a valid character (the same replacements as
// utf8_sanitize of all the bytes at once). Everything it appends is valid UTF-8.
class Utf8Stream {
public:
    // Appends what these bytes complete.
    void push(std::string_view bytes, std::string& out);
    // The end of the stream: an unfinished character becomes U+FFFD.
    void finish(std::string& out);
    std::size_t pending() const { return pending_len_; }   // bytes held back (0 to 3)

private:
    std::uint8_t pending_[4] = {};
    std::size_t pending_len_ = 0;
};

}  // namespace nibbler::text
