// test_model.cpp - the test models (test_model.h).
#include "tests/grammar/test_model.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>

namespace nibbler::grammar::test {

namespace {

// Prose, code and calls in several scripts, for words the schemas do not have.
constexpr std::string_view kTexts = R"T(The quick brown fox jumps over the lazy dog. "Two files; the engine and its tests."
if (a < b && v<int>()) { return x[i] + 1; }  // vector<int> </div> <p>a</p> <b>x</b>
{"name": "Ada Lovelace", "age": 36, "kind": "person", "tags": ["math", "poetry"], "ok": true, "none": null, "x": -1.5e+10}
{"files": [{"path": "src/main.cpp", "lines": 120, "changed": true}, {"path": "tests/a.cpp", "lines": 64, "changed": false}]}
<tool_call>
<function=get_weather>
<parameter=location>
Bogotá, Colombia
</parameter>
<parameter=unit>
celsius
</parameter>
</function>
</tool_call>
[CALL]search[ARGS]{"query": "größe", "max_results": 5, "include": ["*.h"], "mode": null}
Grüße aus Köln, héllo αβγ ελληνικά, Привет мир, 日本語 中文 漢字 テスト, 🎉 😀 ✓ — „so“
2026-12-22T10:00:00+01:00 2026-12-22 10:00:00Z a.b@example.org https://example.com/a?b=c#d 192.168.0.1 ::1
550e8400-e29b-41d4-a716-446655440000 P1DT2H3M {"\u003c/parameter>"} \\ \" \/ \b \f \n \r \t \u00e9
)T";

bool word(unsigned char c) {
    return c >= 0x80 || c == '_' || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

// Pieces of `text` and how often each stands in it: runs of word characters (with a space before) or of others, and
// their beginnings and ends.
void count_pieces(std::string_view text, std::map<std::string, int, std::less<>>& pieces) {
    for (size_t i = 0; i < text.size();) {
        size_t j = i;
        if (text[j] == ' ' && j + 1 < text.size()) ++j;
        const bool w = word(static_cast<unsigned char>(text[j]));
        while (j < text.size() && word(static_cast<unsigned char>(text[j])) == w && j - i < 24) ++j;
        const std::string_view run = text.substr(i, j - i);
        for (size_t n = 2; n <= run.size(); ++n) {
            ++pieces[std::string(run.substr(0, n))];
            if (n < run.size()) ++pieces[std::string(run.substr(run.size() - n))];
        }
        i = j;
    }
}

template <class T>
void shuffle(std::vector<T>& v, std::mt19937_64& rng) {   // the same on every platform
    for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[rng() % i]);
}

std::vector<std::string> make_texts(size_t want, uint64_t seed) {
    std::string all(kTexts);
    std::vector<std::filesystem::path> files;
    for (const char* folder : {"/schemas", "/golden"})
        for (const auto& f : std::filesystem::directory_iterator(test_folder() + folder)) files.push_back(f.path());
    std::sort(files.begin(), files.end());
    for (const auto& f : files) all += read_file(f.string());
    std::erase(all, '\r');

    std::set<std::string> have;
    for (int b = 0; b < 256; ++b) have.insert(std::string(1, static_cast<char>(b)));
    for (const char c : std::string_view(" \n\t-=/*#x0aé\"")) {
        for (const size_t n : {2, 3, 4, 8, 16, 32, 64, 128}) have.insert(std::string(n, c));
    }
    for (size_t n = 1; n <= 44; ++n) have.insert("\n" + std::string(n, ' '));
    for (int i = 0; i < 1000; ++i) {
        have.insert(std::to_string(i));
        if (i < 100) have.insert({static_cast<char>('0' + i / 10), static_cast<char>('0' + i % 10)});
    }
    for (const std::string_view s : {"</", "</p", "</par", "</param", "</parameter", "</parameter>", "</parameter>\n", "\n</",
                                     "</function>", "</function>\n", "<parameter", "<parameter=", "<function=", ">\n", ">\n\n",
                                     "\"}", "\"},", "\"}]", "\"},{\"", "\": \"", "\":\"", "\", \"", "\",\"", "{\"", "[\"",
                                     "\"]", "[]", "{}", "}}", "]}", "}\n", " \xC3", "\xE6\x97", "\x97\xA5", "\xA5\xE6\x9C",
                                     "\xF0\x9F", "\xF0\x9F\x98", "\x9F\x8E\x89", "\xA9\xC3", "\xC3\xA9\xC3", "\"\xF0\x9F"})
        have.insert(std::string(s));
    std::map<std::string, int, std::less<>> pieces;
    count_pieces(all, pieces);
    std::vector<std::pair<int, std::string>> ranked;
    for (const auto& [text, n] : pieces) ranked.emplace_back(-n, text);
    std::sort(ranked.begin(), ranked.end());
    const size_t frequent = have.size() + (want - have.size()) * 2 / 3;
    for (const auto& [n, text] : ranked) {
        if (have.size() >= frequent) break;
        have.insert(text);
    }
    std::mt19937_64 rng(seed);
    while (have.size() < want) {   // stretches that begin and end anywhere
        const size_t n = 2 + rng() % 11, at = rng() % (all.size() - n);
        have.insert(all.substr(at, n));
    }
    std::vector<std::string> out(have.begin(), have.end());
    for (const std::string_view twice : {"a", "\"", "<", "</", " the", "\"}", "\n"}) out.emplace_back(twice);
    out.emplace_back();                 // a token that stands for nothing
    out.push_back(std::string(300, 'x'));   // and one no grammar allows
    shuffle(out, rng);
    return out;
}

constexpr std::string_view kBlockNames[] = {"<|end|>", "<|user|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
                                            "<|image|>", "<|pad|>"};
constexpr std::string_view kJsonNames[] = {"[END]", "[CALL]", "[ARGS]", "<call>", "</call>", "[THINK]", "[/THINK]", "[PAD]",
                                           "[IMG]"};

}  // namespace

TestFront::TestFront(Form form) {
    const bool blocks = form == Form::blocks;
    tokens_ = make_texts(blocks ? 9000 : 5000, blocks ? 11 : 12);
    control_.assign(tokens_.size(), false);
    const std::span<const std::string_view> names = blocks ? std::span<const std::string_view>(kBlockNames) : kJsonNames;
    for (size_t i = 0; i < names.size(); ++i) {   // half of them in the middle
        const size_t at = i % 2 ? tokens_.size() : 1000 + 37 * i;
        tokens_.insert(tokens_.begin() + static_cast<std::ptrdiff_t>(at), std::string(names[i]));
        control_.insert(control_.begin() + static_cast<std::ptrdiff_t>(at), true);
    }
    for (size_t i = 0; i < tokens_.size(); ++i) {
        const auto id = static_cast<int32_t>(i);
        if (control_[i]) names_.emplace(tokens_[i], id);
        else if (!tokens_[i].empty() && tokens_[i].size() <= Vocabulary::kMaxTokenBytes) text_.emplace(tokens_[i], id);
        if (!control_[i]) longest_ = std::max(longest_, std::min(tokens_[i].size(), Vocabulary::kMaxTokenBytes));
    }
    const auto id = [&](std::string_view name) { return names_.at(name); };
    facts_.model_id = "test";
    facts_.vocab = static_cast<int32_t>(tokens_.size());
    ends_ = {id(blocks ? "<|end|>" : "[END]"), id(blocks ? "<|pad|>" : "[PAD]")};
    facts_.end_ids = ends_;
    CallFormat& f = facts_.calls;
    switch (form) {
        case Form::blocks:
            f.open = id("<tool_call>"), f.close = id("</tool_call>");
            f.arguments = CallFormat::Arguments::blocks;
            f.before_name = "\n<function=", f.after_name = ">\n";
            f.before_key = "<parameter=", f.after_key = ">\n", f.after_value = "\n</parameter>\n";
            f.end = "</function>\n";
            break;
        case Form::bare:
            f.open = id("[CALL]");
            f.after_name = "[ARGS]";
            break;
        case Form::named:
            f.open = id("<call>"), f.close = id("</call>");
            f.before_name = "\n{\"name\": \"", f.after_name = "\", \"arguments\": ", f.end = "}\n";
            break;
    }
}

void TestFront::encode(std::string_view text, bool special, std::vector<int32_t>& ids) const {
    for (size_t i = 0; i < text.size();) {
        if (special) {
            bool found = false;
            for (const auto& [name, id] : names_)
                if (text.substr(i).starts_with(name)) {
                    ids.push_back(id);
                    i += name.size();
                    found = true;
                    break;
                }
            if (found) continue;
        }
        size_t limit = std::min(longest_, text.size() - i);
        if (special)   // a text token does not reach into a control token's name
            for (const auto& [name, id] : names_) limit = std::min(limit, text.find(name, i) - i);
        for (size_t n = limit;; --n)
            if (const auto it = text_.find(text.substr(i, n)); it != text_.end()) {
                ids.push_back(it->second);
                i += n;
                break;
            }
    }
}

std::string_view TestFront::token_bytes(int32_t id) const {
    if (id < 0 || id >= facts_.vocab) return {};
    return tokens_[static_cast<size_t>(id)];
}

TestModel::TestModel(Form form)
    : front(form), language(Language::make(front).value()), vocabulary(*language->vocabulary), vocab(front.facts().vocab),
      end(front.facts().end_ids[0]), open(front.facts().calls.open), close(front.facts().calls.close),
      words((static_cast<size_t>(vocab) + 31) / 32) {
    for (int32_t id = 0; id < vocab; ++id) {
        const std::string_view b = bytes(id);
        if (front.special(id) || b.empty() || b.size() > Vocabulary::kMaxTokenBytes) continue;
        sorted.push_back(id);
        if (b.size() == 1) byte_id[static_cast<uint8_t>(b[0])] = id;
    }
    std::stable_sort(sorted.begin(), sorted.end(), [&](int32_t a, int32_t b) { return bytes(a) < bytes(b); });
}

std::string TestModel::with_ids(std::string_view text) const {
    std::string out(text);
    const std::pair<std::string_view, int32_t> names[] = {{"<[END]", end}, {"<[OPEN]", open}, {"<[CLOSE]", close}};
    for (const auto& [name, id] : names)
        for (size_t at; (at = out.find(name)) != std::string::npos;)
            out.replace(at, name.size(), "<[" + std::to_string(id) + "]");
    return out;
}

std::vector<int32_t> TestModel::encode(std::string_view text) const {
    std::vector<int32_t> ids;
    front.encode(text, false, ids);
    return ids;
}

std::vector<int32_t> TestModel::by_bytes(std::string_view text) const {
    std::vector<int32_t> ids;
    for (const char c : text) ids.push_back(byte_id[static_cast<uint8_t>(c)]);
    return ids;
}

std::shared_ptr<const Grammar> compile(const std::string& text, const TestModel& model, std::string& err, CompileStats* stats) {
    Result<std::shared_ptr<const Grammar>> r = compile_gbnf(text, model.language->vocabulary, stats);
    if (r) return *r;
    err = r.error().message;
    return nullptr;
}

bool good(const Result<>& result, std::string& err) {
    if (!result) err = result.error().message;
    return result.has_value();
}

// ---- reading calls ----

namespace {

std::string_view strip(std::string_view s) {
    const size_t a = s.find_first_not_of(" \t\n\r\f\v");
    if (a == std::string_view::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\n\r\f\v") - a + 1);
}

// Where the JSON object at the start of `s` ends; npos when it does not.
size_t object_end(std::string_view s) {
    int depth = 0;
    bool quoted = false;
    for (size_t i = 0; i < s.size(); ++i) {
        if (quoted) {
            if (s[i] == '\\') ++i;
            else if (s[i] == '"') quoted = false;
        } else if (s[i] == '"') {
            quoted = true;
        } else if (s[i] == '{' || s[i] == '[') {
            ++depth;
        } else if (s[i] == '}' || s[i] == ']') {
            if (--depth == 0) return i + 1;
        }
    }
    return std::string_view::npos;
}

bool take(std::string_view& s, std::string_view text) {
    if (!s.starts_with(text)) return false;
    s.remove_prefix(text.size());
    return true;
}

}  // namespace

ReadCall read_call(const CallFormat& f, std::string_view s, KindOf kind_of, const void* context) {
    ReadCall c;
    if (!take(s, f.before_name)) return c;
    const size_t name = s.find(f.after_name);
    if (name == std::string_view::npos) return c;
    c.name = s.substr(0, name);
    s.remove_prefix(name + f.after_name.size());
    if (f.arguments == CallFormat::Arguments::json) {
        const size_t end = object_end(s);
        if (end == std::string_view::npos) return c;
        c.arguments = s.substr(0, end);
        c.complete = s.substr(end) == f.end;
        return c;
    }
    const std::string_view after = strip(f.after_value), end = strip(f.end);
    c.arguments = "{";
    while (take(s, f.before_key)) {
        const size_t key_end = s.find(f.after_key);
        if (key_end == std::string_view::npos) return c;
        const std::string_view key = s.substr(0, key_end);
        s.remove_prefix(key_end + f.after_key.size());
        const size_t stop = std::min(s.find(after), s.find(end));
        if (stop == std::string_view::npos) return c;
        std::string_view value = s.substr(0, stop);
        const size_t white = f.after_value.find(after);
        if (!value.ends_with(f.after_value.substr(0, white))) return c;
        value.remove_suffix(white);
        s.remove_prefix(value.size());
        if (!take(s, f.after_value)) return c;
        const TextKind kind = kind_of(context, c.name, key);
        json::Document d;
        if (c.arguments.size() > 1) c.arguments += ", ";
        json::dump(json::Value::string(key), c.arguments, {.ensure_ascii = false});
        c.arguments += ": ";
        if (kind.text && kind.null && strip(value) == "null") c.arguments += "null";
        else if (!kind.text && d.parse(value)) json::dump(d.root(), c.arguments, {.ensure_ascii = false});
        else json::dump(json::Value::string(value), c.arguments, {.ensure_ascii = false});
    }
    c.arguments += "}";
    c.complete = s == f.end;
    return c;
}

std::vector<ReadCall> read_reply(const TestModel& model, std::span<const int32_t> ids, KindOf kind_of, const void* context,
                                 std::string& content) {
    const CallFormat& f = model.front.facts().calls;
    std::vector<ReadCall> calls;
    std::string body;
    bool in_call = false;
    const auto finish = [&](bool closed) {
        // without a closing token what follows the arguments is outside the call
        std::string_view all = body, rest;
        if (f.close < 0) {
            const size_t name = all.find(f.after_name);
            const size_t args = name == all.npos ? all.npos : object_end(all.substr(name + f.after_name.size()));
            if (args != all.npos) {
                const size_t n = name + f.after_name.size() + args + f.end.size();
                rest = all.substr(std::min(n, all.size())), all = all.substr(0, n);
            }
        }
        calls.push_back(read_call(f, all, kind_of, context));
        if (!closed) calls.back().complete = false;
        content += rest;
        body.clear();
        in_call = false;
    };
    for (const int32_t id : ids) {
        const bool ends = id == model.end;
        if (in_call && (id == f.close || (f.close < 0 && (ends || id == f.open)))) {
            finish(true);
            if (id == f.close) continue;
        }
        if (ends) break;
        if (id == f.open) {
            if (in_call) finish(false);
            in_call = true;
        } else {
            (in_call ? body : content) += model.bytes(id);
        }
    }
    if (in_call) finish(f.close < 0);
    return calls;
}

std::string read_file(const std::string& path) {
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

std::string test_folder() { return GRAMMAR_TEST_DIR; }

}  // namespace nibbler::grammar::test
