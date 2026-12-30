// stops_tests.cpp - stop strings (server/api/stops.h): read from the request, and found in a text whatever pieces it
// comes in. Every way to cut a text into two and three pieces must give what the text gives byte by byte.
#include "server/api/stops.h"

#include <random>

#include "sdk/json/utf8.h"
#include "tests/dialects/check.h"

using namespace nibbler;
using namespace nibbler::api;
using namespace nibbler::test;

namespace {

void reading() {
    struct Case {
        const char* request;
        const char* want;
    };
    const Case cases[] = {
        {"{}", ""},
        {R"({"stop": null})", ""},
        {R"({"stop": "a"})", "a,"},
        {R"({"stop": ""})", ""},
        {R"({"stop": ["a", "", "ü", "b"]})", "a,ü,b,"},
        {R"({"stop": ["a", "b", "c", "d", "e"]})", "error: stop takes at most 4 strings"},
        {R"({"stop": ["a", 5]})", "error: stop must be a string or a list of strings"},
        {R"({"stop": 5})", "error: stop must be a string or a list of strings"},
        {R"({"stop_sequences": ["a", "b", "c", "", "d", "e"]})", "a,b,c,d,e,"},
        {R"({"stop": null, "stop_sequences": ["a"]})", "a,"},
        {R"({"stop": "x", "stop_sequences": ["a"]})", "x,"},
    };
    for (const Case& c : cases) {
        const Json request(c.request);
        const auto got = read_stops(request.root());
        std::string s;
        if (!got) s = "error: " + got.error().message;
        else for (const std::string& stop : *got) s += stop + ",";
        expect(s, c.want, c.request);
    }
}

// All that went out, what was held back at the end, and the string that was found.
std::string run(const std::vector<std::string>& stops, std::span<const std::string_view> pieces) {
    StopMatcher m(stops);
    std::string out;
    for (const std::string_view piece : pieces) m.push(piece, out);
    const std::string held(m.held());
    std::string rest;
    m.flush(rest);
    if (rest != held || !m.held().empty()) return "what is held back is not what flush() gives";
    return out + "|" + held + "|" + (m.hit() ? std::string(m.which()) : "-");
}

void whole_texts() {
    struct Case {
        std::vector<std::string> stops;
        std::string text, want;
    };
    const Case cases[] = {
        {{}, "any text", "any text||-"},
        {{"", ""}, "any text", "any text||-"},
        {{"STOP"}, "", "||-"},
        {{"STOP"}, "go on STOP here", "go on ||STOP"},
        {{"STOP"}, "STOP", "||STOP"},
        {{"STOP"}, "go on STO", "go on |STO|-"},
        {{"STOP"}, "go on STO, but no", "go on STO, but no||-"},
        {{"STOP"}, "SSTSTOSTOP", "SSTSTO||STOP"},
        {{"\n\n"}, "a\nb\n\n\nc", "a\nb||\n\n"},
        {{"zzz", "a determ"}, "This is a deterministic reply", "This is ||a determ"},
        {{"aab"}, "aaaab", "aa||aab"},
        {{"aab"}, "aaaa", "aa|aa|-"},
        {{"b", "abc"}, "xabc", "xa||b"},            // complete first
        {{"bcd", "abcd"}, "xabcd", "x||abcd"},      // complete together: the longer one
        {{"abcd", "bcd"}, "xabcd", "x||abcd"},
        {{"abc", "ab"}, "xabc", "x||ab"},
        {{"abcde", "bcd"}, "xabcdf", "xa||bcd"},
        {{"é"}, "caf\xC3\xA9!", "caf||é"},
        {{"éa"}, "caf\xC3\xA9", "caf|é|-"},
        {{"€"}, "\xC3\xA9\xE2\x82\xAC", "é||€"},
        {{"😀 end"}, "a 😀 en 😀 end b", "a 😀 en ||😀 end"},
    };
    size_t ways = 0;
    for (const Case& c : cases) {
        const std::string_view t = c.text;
        const std::string_view whole[] = {t};
        expect(run(c.stops, whole), c.want, "in one piece: " + c.text);
        bool same = true;
        for (size_t i = 0; i <= t.size(); ++i)
            for (size_t k = i; k <= t.size(); ++k, ++ways) {
                const std::string_view three[] = {t.substr(0, i), t.substr(i, k - i), t.substr(k)};
                same = same && run(c.stops, three) == c.want;
            }
        std::vector<std::string_view> bytes;
        for (size_t i = 0; i < t.size(); ++i) bytes.push_back(t.substr(i, 1));
        check(same, "in every two and three pieces: " + c.text);
        expect(run(c.stops, bytes), c.want, "byte by byte: " + c.text);
    }
    std::printf("%zu texts, %zu ways to cut them\n", std::size(cases), ways);
}

// The plainest way to say what is wanted: the first place at which some string is complete.
std::string expected(const std::vector<std::string>& stops, std::string_view text) {
    for (size_t end = 1; end <= text.size(); ++end) {
        const std::string* longest = nullptr;
        for (const std::string& s : stops)
            if (text.substr(0, end).ends_with(s) && (!longest || s.size() > longest->size())) longest = &s;
        if (longest) return std::string(text.substr(0, end - longest->size())) + "||" + *longest;
    }
    size_t held = 0;
    for (const std::string& s : stops)
        for (size_t n = 1; n < s.size(); ++n)
            if (text.ends_with(std::string_view(s).substr(0, n))) held = std::max(held, n);
    return std::string(text.substr(0, text.size() - held)) + "|" + std::string(text.substr(text.size() - held)) + "|-";
}

void random_texts() {
    std::mt19937 random(1);
    const auto below = [&](size_t n) { return random() % n; };
    static constexpr std::string_view kLetters[] = {"a", "b", "é", "€"};
    const auto word = [&](size_t most, size_t letters) {
        std::string s;
        for (size_t n = 1 + below(most); n > 0; --n) s += kLetters[below(letters)];
        return s;
    };
    int wrong = 0, broken = 0;
    constexpr int kTexts = 20000;
    for (int i = 0; i < kTexts; ++i) {
        const size_t letters = 2 + below(3);
        std::vector<std::string> stops;
        for (size_t n = 1 + below(4); n > 0; --n) stops.push_back(word(4, letters));
        const std::string text = word(16, letters);
        const std::string want = expected(stops, text);
        // pieces of whole characters: then each part that goes out is made of whole characters too
        StopMatcher m(stops);
        std::string out;
        for (size_t at = 0; at < text.size();) {
            size_t end = std::min(text.size(), at + 1 + below(6));
            while (end < text.size() && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) ++end;
            std::string part;
            m.push(std::string_view(text).substr(at, end - at), part);
            const auto* p = reinterpret_cast<const uint8_t*>(part.data());
            broken += json::detail::first_invalid_utf8(p, p + part.size()) != nullptr;
            out += part;
            at = end;
        }
        wrong += out + "|" + std::string(m.held()) + "|" + (m.hit() ? std::string(m.which()) : "-") != want;
    }
    check(wrong == 0, std::to_string(kTexts) + " random texts in random pieces");
    check(broken == 0, "pieces of whole characters stay whole characters");
}

void between_texts() {
    StopMatcher m({"STOP"});
    std::string out;
    m.push("a ST", out);
    m.flush(out);   // a tool call comes here
    m.push("OP b", out);
    expect(out, "a STOP b", "no stop string spans what is not text");
    check(!m.hit() && m.which().empty() && m.active(), "nothing was found");
    m.push("STOP c", out);
    m.push(" d", out);
    m.flush(out);
    expect(out, "a STOP b", "after the string nothing goes out");
    StopMatcher moved = std::move(m);
    check(moved.hit() && moved.which() == "STOP", "a matcher can be moved");
    StopMatcher none;
    out.clear();
    none.push("x", out);
    check(!none.active() && out == "x", "without stop strings every text passes");
}

}  // namespace

int main() {
    reading();
    whole_texts();
    random_texts();
    between_texts();
    return report();
}
