// support.h - what the tests of the example kernels share: a started model, one request with everything that came of
// it, and pictures and a grammar of the tests' own.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <mutex>

#include "sdk/json/builder.h"
#include "sdk/json/json.h"
#include "server/models/kernel_file.h"

namespace fake_test {

using namespace nibbler;
using models::KernelFile;

inline std::atomic<int> g_checks = 0, g_failed = 0;
inline bool check(bool ok, std::string_view what) {
    ++g_checks, g_failed += !ok;
    std::printf("%s %.*s\n", ok ? "ok    " : "FAILED", static_cast<int>(what.size()), what.data());
    return ok;
}
[[noreturn]] inline void stop(const Error& e) {
    std::printf("FAILED %s\n", e.message.c_str());
    std::exit(1);
}
template <class T>
T must(Result<T> r) {
    if (!r) stop(r.error());
    return std::move(*r);
}
// A call that must fail, with this word in its sentence and this fault.
template <class T>
void refused(const Result<T>& r, std::string_view word, Fault fault = Fault::request) {
    check(!r && r.error().message.find(word) != std::string::npos && r.error().fault == fault,
          r ? std::format("accepted, but should not be: {}", word) : "refused: " + r.error().message);
}

struct TestHost final : Host {
    std::mutex mu;
    std::string lines;
    void log(Level, std::string_view line) override {
        std::lock_guard lock(mu);
        lines += line, lines += '\n';
    }
    std::string_view version() const override { return "test"; }
};
inline TestHost g_host;

using Settings = std::vector<std::pair<std::string, std::string>>;

// A kernel with one of its models: the front always, the engine from open() on.
struct Loaded {
    std::unique_ptr<KernelFile> kernel;
    std::string folder;
    Options options;
    Start start;
    Need need;
    std::unique_ptr<Front> front;
    std::unique_ptr<Engine> engine;

    explicit Loaded(std::string_view name, const Settings& settings = {}, bool open_engine = true, std::string_view store = {},
                    uint64_t pool = 0) {
#ifdef _WIN32
        constexpr const char* kFile = "kernel.dll";
#else
        constexpr const char* kFile = "kernel.so";
#endif
        kernel = must(KernelFile::load(std::filesystem::path(FAKE_KERNELS) / name / kFile, g_host));
        folder = std::string(FAKE_MODELS) + "/" + std::string(name) + "/model";
        options = Options(kernel->options());
        for (const auto& [key, value] : settings)
            if (const auto r = options.set(key, value); !r) stop(r.error());
        start = {.folder = folder, .options = &options, .host = &g_host, .pool = pool, .store = store};
        if (!open_engine) return;
        need = must(kernel->plan(start));
        front = must(kernel->front(start));
        start.front = front.get();
        engine = must(kernel->open(start));
    }
    Loaded(const Loaded&) = delete;
    Loaded& operator=(const Loaded&) = delete;

    std::string text(std::span<const int32_t> ids) const {
        std::string s;
        for (const int32_t t : ids) s += front->token_bytes(t);
        return s;
    }
    std::vector<int32_t> ids(std::string_view text, bool special = true) const {
        std::vector<int32_t> out;
        front->encode(text, special, out);
        return out;
    }
};

struct TestSink final : Sink {
    std::mutex mu;
    std::condition_variable wake;
    std::vector<int32_t> ids;
    std::vector<Progress> progress_calls;
    struct Info {
        float logprob;
        std::vector<NibAlternative> top;
    };
    std::vector<Info> infos;
    Finish finish;
    std::string error;
    int dones = 0;

    void progress(const Progress& p) override {
        std::lock_guard lock(mu);
        progress_calls.push_back(p);
        wake.notify_all();
    }
    void tokens(std::span<const int32_t> t, std::span<const TokenInfo> info) override {
        std::lock_guard lock(mu);
        ids.insert(ids.end(), t.begin(), t.end());
        for (const TokenInfo& i : info) infos.push_back({i.logprob, {i.top.begin(), i.top.end()}});
        wake.notify_all();
    }
    void done(const Finish& f) override {
        std::lock_guard lock(mu);
        finish = f, error = f.error, finish.error = error, ++dones;
        wake.notify_all();
    }
    template <class F>
    bool wait(F&& until) {
        std::unique_lock lock(mu);
        return wake.wait_for(lock, std::chrono::seconds(60), until);
    }
    void wait_done() {
        if (!wait([&] { return dones > 0; })) stop({"a request did not end within a minute"});
    }
};

struct Call {
    std::string name, arguments, pieces, raw;   // pieces: the arguments as they came
    bool complete = false;
};
// A reply, read by the front's parser.
struct Reply {
    std::vector<int32_t> ids;
    std::string thinking, content;
    std::vector<Call> calls;
    bool ended = false;           // by an end token
    std::string wrong;            // events that contradict each other
};
inline Reply read(const Front& front, const Prompt& prompt, std::span<const int32_t> ids) {
    Reply r;
    r.ids.assign(ids.begin(), ids.end());
    const auto parser = front.parser(prompt);
    std::vector<Event> events;
    if (parser->thinking() != prompt.thinking) r.wrong = "thinking() at the start";
    const auto take = [&] {
        for (const Event& e : events) {
            if (e.kind == EventKind::reasoning) r.thinking += e.text;
            if (e.kind == EventKind::content) r.content += e.text;
            if (e.kind == EventKind::tool_start) r.calls.push_back({std::string(e.name), "", "", "", false});
            if (e.kind >= EventKind::tool_start && e.call + 1 != r.calls.size()) r.wrong = "the number of a call";
            if (r.calls.empty()) continue;
            Call& c = r.calls.back();
            if (e.kind == EventKind::tool_args) c.pieces += e.text;
            if (e.kind != EventKind::tool_end) continue;
            if (c.name != e.name || c.pieces != e.text) r.wrong = "the end of a call";
            c.arguments = e.text, c.raw = e.raw, c.complete = e.complete;
        }
        events.clear();
    };
    for (const int32_t id : ids) {
        if (r.ended) r.wrong = "tokens behind the end";
        r.ended = parser->push(id, events);
        take();
    }
    if (!r.ended) parser->finish(events), take();
    return r;
}

// A chat request with one user message; `more`: further members of the request, each with a comma in front.
inline std::string user(std::string_view text, std::string_view more = {}) {
    std::string s;
    json::Builder b(s);
    b.begin_object().key("messages").begin_array().begin_object().member("role", "user").member("content", text);
    b.end_object().end_array();
    return s + std::string(more) + "}";
}

// What one request gave.
struct Answer : Reply {
    std::unique_ptr<Prompt> prompt;
    TestSink sink;
    std::string shown;    // the prompt as text
};
using Change = std::function<void(Request&)>;
// Runs a request to its end. An error stops the test: requests that fail are made by hand.
inline std::unique_ptr<Answer> ask(Loaded& m, std::string_view json, const Change& change = {}, const RenderOptions& render = {}) {
    auto a = std::make_unique<Answer>();
    a->prompt = must(m.front->chat(json, render));
    a->shown = m.text(a->prompt->ids);
    if (!render.media.empty())
        if (const auto r = m.engine->prepare(*a->prompt, true); !r) stop(r.error());
    Request r;
    r.prompt = a->prompt.get();
    r.max_tokens = 4000;
    if (change) change(r);
    must(m.engine->submit(r, &a->sink));
    a->sink.wait_done();
    static_cast<Reply&>(*a) = read(*m.front, *a->prompt, a->sink.ids);
    return a;
}
// submit() alone, for requests that must be refused.
inline Result<uint64_t> try_submit(Loaded& m, std::string_view json, const Change& change) {
    const auto prompt = must(m.front->chat(json, {}));
    Request r;
    r.prompt = prompt.get(), r.max_tokens = 10;
    change(r);
    TestSink sink;
    auto id = m.engine->submit(r, &sink);
    if (id) m.engine->cancel(*id), sink.wait_done();
    return id;
}

// A picture or video of plain frames.
struct TestMedia final : Media {
    std::vector<uint32_t> colours;   // one a frame
    mutable std::atomic<int> reads = 0;
    TestMedia(MediaKind k, int32_t w, int32_t h, double speed, std::vector<uint32_t> c) : colours(std::move(c)) {
        static std::atomic<uint64_t> next = 1000;
        kind = k, width = w, height = h, fps = speed, frames = static_cast<int64_t>(colours.size()), content = ++next;
    }
    Result<> read(std::span<const int64_t> numbers, const std::function<void(std::span<const uint8_t>)>& frame) const override {
        ++reads;
        std::vector<uint8_t> rgb(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
        for (const int64_t n : numbers) {
            if (n < 0 || n >= frames) return fail("there is no frame {}", n);
            for (size_t i = 0; i < rgb.size(); ++i)
                rgb[i] = static_cast<uint8_t>(colours[static_cast<size_t>(n)] >> (16 - 8 * (i % 3)));
            frame(rgb);
        }
        return {};
    }
};

// A grammar that is a row of parts, each one of: a text; one of several texts of which none begins another; the rest of
// a JSON string with its closing quote; any number of one letter; a control token.
struct Part {
    enum class Kind { one_of, string, many, token } kind;
    std::vector<std::string> texts;   // many: the letter
    int32_t token = -1;
};
inline Part one_of(std::vector<std::string> texts) { return {Part::Kind::one_of, std::move(texts)}; }
inline Part token(int32_t id) { return {Part::Kind::token, {}, id}; }

struct TestGrammar final : Grammar {
    const Front& front;
    std::vector<Part> parts;
    int32_t cap;   // at most this many allowed tokens go into the list, whatever the engine can take
    mutable std::atomic<int> starts = 0, fills = 0, accepts = 0, rolled_back = 0, deepest = 0, wrong = 0;
    TestGrammar(const Front& f, std::vector<Part> p, int32_t most = 1 << 20) : front(f), parts(std::move(p)), cap(most) {}

    struct State final : GrammarState {
        const TestGrammar& g;
        struct Place {
            size_t part = 0;
            std::string text;   // of it, so far
        };
        std::vector<Place> places{{}};   // one more than accepted tokens
        explicit State(const TestGrammar& grammar) : g(grammar) {}

        bool step(Place& p, char c) const {
            while (p.part < g.parts.size()) {
                const Part& part = g.parts[p.part];
                if (part.kind == Part::Kind::token) return false;
                if (part.kind == Part::Kind::many) {
                    if (c == part.texts[0][0]) return true;
                    ++p.part;
                    continue;
                }
                if (part.kind == Part::Kind::string) {
                    if (c == '"') ++p.part;
                    return c == '"' || (static_cast<unsigned char>(c) >= 0x20 && c != '\\');
                }
                p.text += c;
                for (const std::string& t : part.texts) {
                    if (!t.starts_with(p.text)) continue;
                    if (t == p.text) p = {p.part + 1, {}};
                    return true;
                }
                return false;
            }
            return false;
        }
        bool walk(Place& p, int32_t id) const {
            if (p.part >= g.parts.size()) return false;
            if (g.front.special(id)) return g.parts[p.part].kind == Part::Kind::token && g.parts[p.part].token == id && (++p.part, true);
            for (const char c : g.front.token_bytes(id))
                if (!step(p, c)) return false;
            return true;
        }
        bool accept(int32_t id) override {
            Place p = places.back();
            if (!walk(p, id)) return false;
            places.push_back(std::move(p));
            ++g.accepts;
            return true;
        }
        void rollback(int32_t count) override {
            if (count < 0 || static_cast<size_t>(count) >= places.size()) return void(++g.wrong);
            places.resize(places.size() - static_cast<size_t>(count));
            g.rolled_back += count, g.deepest = std::max<int>(g.deepest, count);
        }
        int32_t fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int32_t list_cap) override {
            ++g.fills;
            const int32_t vocab = g.front.facts().vocab;
            if (bits.size() != static_cast<size_t>(vocab + 31) / 32) ++g.wrong;
            std::ranges::fill(bits, 0u);
            list.clear();
            for (int32_t t = 0; t < vocab; ++t)
                if (Place p = places.back(); walk(p, t)) list.push_back(t), bits[static_cast<size_t>(t) >> 5] |= 1u << (t & 31);
            if (list.size() <= static_cast<size_t>(std::min(list_cap, g.cap))) return static_cast<int32_t>(list.size());
            list.clear();
            return -1;
        }
        bool done() const override { return places.back().part == g.parts.size(); }
    };
    std::unique_ptr<GrammarState> start() const override {
        ++starts;
        return std::make_unique<State>(*this);
    }
};

}  // namespace fake_test
