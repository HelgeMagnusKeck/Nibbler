// text_tests.cpp - the tokenizer helpers of the SDK: BytePairs against a merge written the plain way, over random
// vocabularies and texts and from several threads, and Utf8Stream against the replacement of a whole text at once.
#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "sdk/text/bpe.h"
#include "sdk/text/utf8.h"

using namespace nibbler::text;

namespace {

int g_failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok    " : "FAILED", what);
    if (!ok) ++g_failed;
}

struct Vocabulary {
    std::string bytes;
    std::vector<uint32_t> offset{0};
    std::map<std::string, int32_t> ids;
    BytePairs pairs;
    void add(const std::string& t) {
        ids.emplace(t, static_cast<int32_t>(offset.size()) - 1);
        bytes += t;
        offset.push_back(static_cast<uint32_t>(bytes.size()));
    }
};

// All single bytes in a random order, then joins of two earlier tokens over a small alphabet.
void make(Vocabulary& v, uint32_t seed, size_t joins) {
    std::mt19937 rng(seed);
    std::vector<int> order(256);
    for (int i = 0; i < 256; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    for (int b : order) v.add(std::string(1, static_cast<char>(b)));
    std::vector<std::string> parts{"a", "b", "c", "d", " "};
    while (joins > 0) {
        const std::string t = parts[rng() % parts.size()] + parts[rng() % parts.size()];
        if (t.size() > 40 || v.ids.contains(t)) continue;
        v.add(t);
        parts.push_back(t);
        --joins;
    }
    std::string error;
    check(v.pairs.build(v.bytes.data(), v.offset, &error), "a random vocabulary builds");
}

// The rule itself: join the neighbours whose join has the lowest id, the leftmost first, until none is a token. A
// piece that is a token is that token.
std::vector<int32_t> plain(const Vocabulary& v, const std::string& piece) {
    if (const auto it = v.ids.find(piece); it != v.ids.end()) return {it->second};
    std::vector<std::string> parts;
    for (char c : piece) parts.emplace_back(1, c);
    for (;;) {
        size_t at = parts.size();
        int32_t best = INT32_MAX;
        for (size_t i = 0; i + 1 < parts.size(); ++i)
            if (const auto it = v.ids.find(parts[i] + parts[i + 1]); it != v.ids.end() && it->second < best)
                best = it->second, at = i;
        if (at == parts.size()) break;
        parts[at] += parts[at + 1];
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(at) + 1);
    }
    std::vector<int32_t> out;
    for (const auto& p : parts) out.push_back(v.ids.at(p));
    return out;
}

bool same_as_plain(const Vocabulary& v, uint32_t seed, int texts) {
    std::mt19937 rng(seed);
    std::vector<int32_t> got;
    for (int i = 0; i < texts; ++i) {
        // mostly short pieces, some longer than any fixed buffer
        const size_t n = 1 + (i % 50 == 0 ? rng() % 900 : rng() % 24);
        std::string s;
        for (size_t k = 0; k < n; ++k) s += rng() % 40 == 0 ? static_cast<char>(rng()) : "abcd "[rng() % 5];
        for (int again = 0; again < 2; ++again) {   // the second time from the cache
            got.clear();
            v.pairs.encode(reinterpret_cast<const uint8_t*>(s.data()), s.size(), got);
            if (got != plain(v, s)) return false;
        }
    }
    return true;
}

void test_pairs() {
    Vocabulary a, b;
    make(a, 1, 600);
    make(b, 2, 600);
    check(same_as_plain(a, 3, 5000), "5000 pieces as the plain rule merges them");
    // The same pieces through both vocabularies, one after the other on one thread: a cached piece must not come back
    // with the other vocabulary's tokens.
    bool ok = true;
    for (uint32_t s = 0; s < 40; ++s) ok = ok && same_as_plain(a, 100 + s, 40) && same_as_plain(b, 100 + s, 40);
    check(ok, "two vocabularies in turn on one thread");
    bool each[8] = {};
    {
        std::vector<std::jthread> threads;
        for (uint32_t t = 0; t < 8; ++t)
            threads.emplace_back([&, t] { each[t] = same_as_plain(t % 2 ? a : b, 200 + t, 1500); });
    }
    ok = true;
    for (bool e : each) ok = ok && e;
    check(ok, "eight threads at once");

    const auto* word = reinterpret_cast<const uint8_t*>("ab?");
    const auto it = a.ids.find("ab");
    check(a.pairs.find(word, 2) == (it == a.ids.end() ? -1 : it->second) && a.pairs.find(word, 3) == -1, "find");

    Vocabulary twice;
    for (int i = 0; i < 256; ++i) twice.add(std::string(1, static_cast<char>(i)));
    twice.add("ab"), twice.add("ab");
    std::string error;
    check(!twice.pairs.build(twice.bytes.data(), twice.offset, &error) && !error.empty(), "two equal tokens are refused");
    Vocabulary few;
    few.add("a");
    error.clear();
    check(!few.pairs.build(few.bytes.data(), few.offset, &error) && !error.empty(), "a missing byte is refused");
}

void test_utf8() {
    const struct { std::string in, out; } cases[] = {
        {"plain", "plain"},
        {"\xE2\x82\xAC", "\xE2\x82\xAC"},
        {"a\xFFz", "a\xEF\xBF\xBDz"},
        {"\xE2\x82", "\xEF\xBF\xBD"},                                       // unfinished: one replacement
        {"\xED\xA0\x80", "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD"},           // a surrogate: one per byte
        {"\xC0\xAF", "\xEF\xBF\xBD\xEF\xBF\xBD"},                           // overlong
        {"\xF0\x9F\x98\x80!", "\xF0\x9F\x98\x80!"},
    };
    bool ok = true;
    for (const auto& c : cases) {
        std::string got;
        utf8_sanitize(c.in, got);
        ok = ok && got == c.out && utf8_valid(got) && utf8_valid(c.in) == (c.in == c.out);
    }
    check(ok, "invalid bytes become U+FFFD as in Python");

    std::mt19937 rng(7);
    const std::string parts[] = {"x", "\xC3\xBC", "\xE2\x82\xAC", "\xF0\x9F\x98\x80", "\xE2", "\x82", "\xF0\x9F", "\xFF"};
    ok = true;
    for (int i = 0; i < 20000 && ok; ++i) {
        std::string whole, want, got;
        for (int k = 0; k < 12; ++k) whole += parts[rng() % std::size(parts)];
        utf8_sanitize(whole, want);
        Utf8Stream stream;
        for (size_t at = 0; at < whole.size();) {
            const size_t n = std::min<size_t>(1 + rng() % 5, whole.size() - at);
            stream.push(std::string_view(whole).substr(at, n), got);
            ok = ok && utf8_valid(got) && stream.pending() < 4;
            at += n;
        }
        stream.finish(got);
        ok = ok && got == want && stream.pending() == 0;
    }
    check(ok, "20000 texts cut anywhere come out as if they came whole");
}

}  // namespace

int main() {
    test_pairs();
    test_utf8();
    if (g_failed) std::printf("%d checks FAILED\n", g_failed);
    else std::printf("all checks passed\n");
    return g_failed ? 1 : 0;
}
