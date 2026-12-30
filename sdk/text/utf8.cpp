// UTF-8 validation and replacement of invalid bytes for the tokenizer (see utf8.h).
#include "sdk/text/utf8.h"

#include <cstring>

namespace nibbler::text {

namespace detail {

Seq utf8_sequence(const std::uint8_t* s, std::size_t avail, std::size_t* len) {
    const std::uint8_t b = s[0];
    if (b < 0x80) {
        *len = 1;
        return Seq::kChar;
    }
    // Continuation bytes allowed after the lead; the second byte's range excludes overlong forms, surrogates and
    // code points above U+10FFFF (Unicode table 3-7).
    std::size_t need;
    std::uint8_t lo = 0x80, hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) need = 1;
    else if (b == 0xE0) need = 2, lo = 0xA0;
    else if (b == 0xED) need = 2, hi = 0x9F;
    else if (b >= 0xE1 && b <= 0xEF) need = 2;
    else if (b == 0xF0) need = 3, lo = 0x90;
    else if (b == 0xF4) need = 3, hi = 0x8F;
    else if (b >= 0xF1 && b <= 0xF3) need = 3;
    else {
        *len = 1;
        return Seq::kInvalid;
    }
    for (std::size_t i = 1; i <= need; ++i) {
        if (i >= avail) {
            *len = i;
            return Seq::kIncomplete;
        }
        if (s[i] < lo || s[i] > hi) {
            *len = i;
            return Seq::kInvalid;
        }
        lo = 0x80, hi = 0xBF;
    }
    *len = need + 1;
    return Seq::kChar;
}

}  // namespace detail

namespace {

// Bytes from s up to the first byte >= 0x80 (or n): eight at a time.
std::size_t ascii_prefix(const std::uint8_t* s, std::size_t n) {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        std::uint64_t v;
        std::memcpy(&v, s + i, 8);
        if (v & 0x8080808080808080ull) break;
    }
    while (i < n && s[i] < 0x80) ++i;
    return i;
}

}  // namespace

bool utf8_valid(std::string_view bytes) {
    const auto* s = reinterpret_cast<const std::uint8_t*>(bytes.data());
    const std::size_t n = bytes.size();
    std::size_t i = 0;
    while (i < n) {
        i += ascii_prefix(s + i, n - i);
        while (i < n && s[i] >= 0x80) {
            std::size_t len;
            if (detail::utf8_sequence(s + i, n - i, &len) != detail::Seq::kChar) return false;
            i += len;
        }
    }
    return true;
}

void utf8_sanitize(std::string_view bytes, std::string& out) {
    const auto* s = reinterpret_cast<const std::uint8_t*>(bytes.data());
    const std::size_t n = bytes.size();
    std::size_t i = 0;
    while (i < n) {
        const std::size_t a = ascii_prefix(s + i, n - i);
        out.append(bytes.data() + i, a);
        i += a;
        while (i < n && s[i] >= 0x80) {
            std::size_t len;
            if (detail::utf8_sequence(s + i, n - i, &len) == detail::Seq::kChar) out.append(bytes.data() + i, len);
            else out.append("\xEF\xBF\xBD", 3);  // an unfinished sequence at the end is invalid too
            i += len;
        }
    }
}

void Utf8Stream::push(std::string_view bytes, std::string& out) {
    const auto* s = reinterpret_cast<const std::uint8_t*>(bytes.data());
    const std::size_t n = bytes.size();
    std::size_t i = 0;
    // finish the held-back character first: the held bytes are a valid start, so the sequence covers all of them
    while (pending_len_ > 0 && i < n) {
        std::uint8_t tmp[4];
        std::memcpy(tmp, pending_, pending_len_);
        const std::size_t take = std::min<std::size_t>(4 - pending_len_, n - i);
        std::memcpy(tmp + pending_len_, s + i, take);
        std::size_t len;
        const detail::Seq k = detail::utf8_sequence(tmp, pending_len_ + take, &len);
        if (k == detail::Seq::kIncomplete) {
            std::memcpy(pending_ + pending_len_, s + i, take);
            pending_len_ += take;
            return;
        }
        if (k == detail::Seq::kChar) out.append(reinterpret_cast<const char*>(tmp), len);
        else out.append("\xEF\xBF\xBD", 3);
        i += len - pending_len_;
        pending_len_ = 0;
    }
    std::size_t run = i;  // start of bytes that are valid so far and not yet appended
    while (i < n) {
        if (s[i] < 0x80) {
            ++i;
            continue;
        }
        std::size_t len;
        const detail::Seq k = detail::utf8_sequence(s + i, n - i, &len);
        if (k == detail::Seq::kChar) {
            i += len;
            continue;
        }
        out.append(bytes.data() + run, i - run);
        if (k == detail::Seq::kIncomplete) {
            std::memcpy(pending_, s + i, n - i);
            pending_len_ = n - i;
            return;
        }
        out.append("\xEF\xBF\xBD", 3);
        i += len;
        run = i;
    }
    out.append(bytes.data() + run, n - run);
}

void Utf8Stream::finish(std::string& out) {
    if (pending_len_ > 0) out.append("\xEF\xBF\xBD", 3);
    pending_len_ = 0;
}

}  // namespace nibbler::text
