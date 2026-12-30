// script.cpp - reading the commands (script.h).
#include "script.h"

#include <algorithm>
#include <charconv>

namespace fake_full {

using namespace nibbler;

namespace {

// The number at the end of `text`, which loses it and the blank in front; -1 when there is none that fits.
int32_t last_number(std::string_view& text, int32_t high) {
    const size_t blank = text.rfind(' ');
    const std::string_view digits = text.substr(blank == text.npos ? 0 : blank + 1);
    int32_t n = 0;
    const auto r = std::from_chars(digits.data(), digits.data() + digits.size(), n);
    if (r.ec != std::errc() || r.ptr != digits.data() + digits.size() || n < 1 || n > high) return -1;
    text = text.substr(0, blank == text.npos ? 0 : blank);
    return n;
}

std::string loud(std::string_view text) {
    std::string s(text);
    for (char& c : s)
        if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
    return s;
}

}  // namespace

void append(std::vector<Step>& steps, const std::vector<int32_t>& tokens) {
    for (const int32_t t : tokens) steps.push_back({Step::Kind::token, t});
}

void fill_in(const FullFront& front, std::vector<Step>& steps, Step::Kind kind, std::string_view text) {
    if (std::ranges::none_of(steps, [&](const Step& s) { return s.kind == kind; })) return;
    const std::vector<int32_t> tokens = front.encoded(text);
    std::vector<Step> out;
    for (const Step& s : steps) {
        if (s.kind == kind) append(out, tokens);
        else out.push_back(s);
    }
    steps = std::move(out);
}

Result<Script> read_script(const FullFront& front, std::string_view message, bool shout) {
    constexpr int32_t kMost = 100'000;
    Script s;
    bool scripted = false;
    std::string_view before;   // the command of the line before
    for (std::string_view left = message; !left.empty();) {
        std::string_view line = left.substr(0, left.find('\n'));
        left.remove_prefix(std::min(line.size() + 1, left.size()));
        if (line.ends_with('\r')) line.remove_suffix(1);
        if (line.size() < 2 || line[0] != '!' || line[1] < 'a' || line[1] > 'z') continue;
        const std::string_view command = line.substr(1, line.find(' ') - 1);
        std::string_view rest = line.substr(std::min(command.size() + 2, line.size()));
        scripted = true;
        const auto repeat = [&](std::vector<Step>& to) -> Result<> {
            const int32_t n = last_number(rest, kMost);
            const std::vector<int32_t> token = front.encoded(rest, true);
            if (n < 0 || token.empty()) return fail("!{} takes a token and how often: 1 to {}", command, kMost);
            to.insert(to.end(), static_cast<size_t>(n), {Step::Kind::token, token[0]});
            return {};
        };
        if (command == "say") {
            if (before == "say") append(s.answer, front.encoded("\n"));
            append(s.answer, front.encoded(shout ? loud(rest) : std::string(rest)));
        } else if (command == "raw") {
            append(s.answer, front.encoded(rest, true));
        } else if (command == "think") {
            append(s.thinking, front.encoded(rest, true));
        } else if (command == "think-long") {
            const int32_t n = last_number(rest, kMost);
            if (n < 0) return fail("!think-long takes a number of tokens: 1 to {}", kMost);
            const std::vector<int32_t> words = front.encoded(" on and");
            for (size_t i = 0; i < static_cast<size_t>(n); ++i)
                s.thinking.push_back({Step::Kind::token, words[i % words.size()]});
        } else if (command == "think-repeat") {
            NIBBLER_TRY(repeat(s.thinking));
        } else if (command == "repeat") {
            NIBBLER_TRY(repeat(s.answer));
        } else if (command == "call") {
            const std::string_view name = rest.substr(0, rest.find(' '));
            const std::string_view arguments = rest.substr(std::min(name.size() + 1, rest.size()));
            if (name.empty()) return fail("!call takes a name and the arguments as JSON");
            append(s.answer, front.call_opening(name));
            append(s.answer, front.encoded(arguments.empty() ? "{}" : arguments));
            s.answer.push_back({Step::Kind::token, kEndCall});
        } else if (command == "junk") {
            append(s.answer, front.encoded("]~[user]~[", true));
        } else if (command == "slow") {
            const int32_t ms = last_number(rest, 10'000);
            if (ms < 0) return fail("!slow takes milliseconds: 1 to 10000");
            s.answer.push_back({Step::Kind::slow, ms});
        } else if (command == "fail") {
            s.answer.push_back({Step::Kind::fail});
        } else if (command == "hang") {
            s.answer.push_back({Step::Kind::hang});
        } else if (command == "prompt") {
            s.answer.push_back({Step::Kind::tell_prompt});
        } else if (command == "describe") {
            s.answer.push_back({Step::Kind::tell_pictures});
        } else if (command == "request") {
            s.answer.push_back({Step::Kind::tell_request});
        } else {
            return fail("the fake model has no command '!{}'", command);
        }
        before = command;
    }
    if (!scripted) append(s.answer, front.encoded(shout ? loud(message) : std::string(message)));
    return s;
}

void continue_call(const FullFront& front, std::vector<Step>& answer, std::string_view forced, std::string_view otherwise) {
    const auto is = [](int32_t id) { return [id](const Step& s) { return s.kind == Step::Kind::token && s.value == id; }; };
    std::vector<Step> rest;
    for (const Step& s : answer)   // what happens to the request happens still
        if (s.kind == Step::Kind::slow || s.kind == Step::Kind::fail || s.kind == Step::Kind::hang) rest.push_back(s);
        else if (is(kCall)(s)) break;
    auto call = std::ranges::find_if(answer, is(kCall));
    if (call == answer.end()) {
        answer.clear();
        append(answer, front.call_opening(otherwise));
        append(answer, front.encoded("{}"));
        answer.push_back({Step::Kind::token, kEndCall});
        call = answer.begin();
    }
    const auto opened = forced.empty() ? static_cast<ptrdiff_t>(front.call_opening().size())
                                       : std::find_if(call, answer.end(), is(kArgs)) + 1 - call;
    call += std::min(opened, answer.end() - call);
    rest.insert(rest.end(), call, answer.end());
    answer = std::move(rest);
}

}  // namespace fake_full
