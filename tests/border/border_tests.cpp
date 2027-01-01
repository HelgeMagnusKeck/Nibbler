// border_tests.cpp - every field of the interface in both directions, through a real kernel file (mirror.cpp), and the
// files that must be refused.
#include <chrono>
#include <cstdio>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "server/models/kernel_file.h"
#include "tests/border/values.h"

using namespace border_test;
using nibbler::models::KernelFile;

namespace {

int g_failed = 0;
void check(bool ok, std::string_view what) {
    std::printf("%s %.*s\n", ok ? "ok    " : "FAILED", static_cast<int>(what.size()), what.data());
    if (!ok) ++g_failed;
}

struct TestHost final : Host {
    Level level{};
    std::string line;
    void log(Level l, std::string_view s) override { level = l, line = s; }
    std::string_view version() const override { return "the server"; }
};

// Allows 4, then 65, then nothing more.
struct TestState final : GrammarState {
    int at = 0;
    bool accept(int32_t id) override {
        if (id != (at == 0 ? 4 : 65) || at > 1) return false;
        ++at;
        return true;
    }
    void rollback(int32_t count) override { at -= count; }
    int32_t fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int32_t cap) override {
        if (cap >= 2) {
            list = {4, 65};
            return 2;
        }
        bits[0] = 1u << 4, bits[1] = 0, bits[2] = 1u << 1;
        return -1;
    }
    bool done() const override { return at == 2; }
};
int g_grammars = 0;
struct TestGrammar final : Grammar {
    TestGrammar() { ++g_grammars; }
    ~TestGrammar() override { --g_grammars; }
    std::unique_ptr<GrammarState> start() const override { return std::make_unique<TestState>(); }
};

struct TestSink final : Sink {
    std::mutex mu;
    std::condition_variable wake;
    Progress p;
    std::vector<int32_t> ids;
    std::vector<float> logprobs;
    std::vector<int32_t> alternatives;
    Finish f;
    std::string error;
    bool over = false;
    void progress(const Progress& x) override { p = x; }
    void tokens(std::span<const int32_t> t, std::span<const TokenInfo> info) override {
        ids.assign(t.begin(), t.end());
        for (const auto& i : info) {
            logprobs.push_back(i.logprob);
            for (const auto& a : i.top) alternatives.push_back(a.id), logprobs.push_back(a.logprob);
        }
    }
    void done(const Finish& x) override {
        std::lock_guard lock(mu);
        f = x, error = x.error, over = true;
        wake.notify_one();
    }
    void wait() {
        std::unique_lock lock(mu);
        wake.wait(lock, [&] { return over; });
    }
};

std::filesystem::path file(std::string_view name) {
#ifdef _WIN32
    return std::filesystem::path(BORDER_KERNELS) / name / "kernel.dll";
#else
    return std::filesystem::path(BORDER_KERNELS) / name / "kernel.so";
#endif
}

void refused() {
    TestHost host;
    for (const auto& [name, word] : {std::pair{"version", "interface"}, {"incomplete", "incomplete"}, {"none", "nibbler_kernel"},
                                     {"not there", "not there"}}) {
        const auto k = KernelFile::load(file(name), host);
        check(!k && k.error().message.find(word) != std::string::npos,
              std::format("refused: {}", k ? "(loaded)" : k.error().message));
    }
}

void the_mirror() {
    TestHost host;
    auto loaded = KernelFile::load(file("mirror"), host);
    check(loaded.has_value(), loaded ? "the mirror loads" : loaded.error().message);
    if (!loaded) return;
    std::unique_ptr<KernelFile> k = std::move(*loaded);
    check(k->name() == "mirror" && k->version() == "1.2.3" && k->commit() == "abc" && k->gpu() == "amd", "its name");
    const auto t = k->options();
    check(t.size() == 3 && t[0].name == "flag" && t[0].key == "aFlag" && t[0].help == "a flag" && t[0].def == "on" &&
              t[0].title == "A title" && t[1].title.empty() &&
              t[1].kind == OptionKind::integer && t[1].changes_output && !t[0].changes_output && t[1].def.empty() &&
              t[1].section == "flag" && t[0].section.empty() &&
              t[2].kind == OptionKind::choice && t[2].choices == "x|y",
          "its options");
    const auto no = k->start_gpu();
    check(!no && no.error().message.ends_with("a GPU is gfx0") && k->start_gpu().has_value(), "its GPU, no and yes");
    const auto free = k->memory();
    check(free && same(*free, kMemory), "the free memory");
    const auto held = k->held();
    check(held && held->process && same(held->memory, kHeld), "the memory in use");
    const auto model = k->probe(kFolder);
    check(model && model->id == "mirror" && model->max_context == 1234 && !k->probe("other"), "probe, yes and no");

    Options o(k->options());
    check(o.set("flag", "off") && o.set("count", "1") && !o.set("count", "x") && !o.set("choice", "z") && !o.set("new", "1"),
          "options are checked");
    auto front = k->front({.folder = kFolder, .options = &o});
    check(front && host.level == Host::Level::warning && host.line == "a line", "the front opens and logs");
    check(!k->front({.folder = "other", .options = &o}), "a front that cannot open");
    const Facts& f = (*front)->facts();
    check(f.model_id == "mirror" && f.vocab == 70 && f.max_context == 1234 && same(f.end_ids, {5, 6}) && f.think_open == 10 &&
              f.think_close == 3 && same(f.wrap_up, {1, 2, 3}) && f.efforts.size() == 2 && f.efforts[1] == "high" &&
              same(f.sampling, kSampling) && f.route_layers == 2 && f.route_experts == 16 && f.route_top_k == 3 &&
              f.calls.open == 30 && f.calls.close == 31 && f.calls.before_name == "a " && f.calls.after_name == " b" &&
              f.calls.arguments == CallFormat::Arguments::blocks && f.calls.before_key == "c " && f.calls.after_key == " d" &&
              f.calls.after_value == " e" && f.calls.end == " f" && same(f.calls.opening, {40, 41}),
          "the facts");
    std::vector<int32_t> ids{1};
    (*front)->encode("four", true, ids);
    check(same(ids, {1, 4, 1}), "encode appends");
    check((*front)->token_bytes(1) == "\xFF" && (*front)->token_bytes(99).empty() && (*front)->special(2) && !(*front)->special(1),
          "the bytes of tokens");

    const auto prompt = (*front)->chat("{}", {.open_reply = false, .want_text = true});
    check(prompt && same((*prompt)->ids, {1, 2, 4}) && same((*prompt)->after_thinking, {8, 9}) && (*prompt)->thinking && (*prompt)->may_think &&
              (*prompt)->effort == "high" && (*prompt)->text == "{} shut",
          "a chat prompt");
    const auto empty = (*front)->chat("", {});
    check(!empty && empty.error().message == "an empty request" && empty.error().fault == Fault::request,
          "a chat request that is refused");
    const TestPicture picture;
    const TestVideo video;
    const Media* const media[] = {&picture, &video};
    const auto shown = (*front)->chat("{}", {.want_text = true, .grammar_writes_calls = true, .media = media});
    check(shown && (*shown)->text == "{} open g", shown ? "a prompt with a picture and a video" : shown.error().message);
    const auto text = (*front)->prompt("abc", true);
    const std::vector<int32_t> given{3, 1, 4, 1};
    const auto tokens = (*front)->prompt(given);
    check(text && same((*text)->ids, {3, 1}) && !(*text)->thinking && !(*text)->may_think && tokens && same((*tokens)->ids, {3, 1, 4, 1}),
          "prompts from text and from tokens");

    std::vector<Event> e;
    const auto parser = (*front)->parser(**prompt);
    const bool more = parser->push(4, e);
    check(!more && e.size() == 5 && e[0].kind == EventKind::reasoning && e[0].text == "piece 4" &&
              e[1].kind == EventKind::content && e[2].kind == EventKind::tool_start && e[2].name == "f" && e[2].call == 3 &&
              e[3].kind == EventKind::tool_args && e[3].text == "{" && e[4].kind == EventKind::tool_end && e[4].complete && e[4].raw == "<f>{}</f>" && parser->thinking(),
          "the events of a token");
    e.clear();
    const bool ended = parser->push(5, e);
    e.clear();
    parser->finish(e);
    check(ended && e.size() == 1 && !e[0].complete && e[0].call == 4 && e[0].name == "g" && !parser->thinking(), "the end of a reply");

    Start start{kFolder, &o, nullptr, nullptr, &host, kPool, kStore};
    const auto need = k->plan(start);
    check(need && need->device_fixed == 1 && need->pool_min == 2 && need->pool_want == 3 && need->pool_per_token == 4 &&
              need->pinned == 5 && need->context == 6 && need->slots == 7 && need->load_seconds == 8.5 &&
              need->abilities.ends_thinking && !need->abilities.grammar && need->abilities.logprobs &&
              !need->abilities.one_call && need->abilities.routes && !need->abilities.trim && need->abilities.pictures &&
              !need->abilities.videos && need->detail == "{\"a\":1}",
          need ? "the plan" : need.error().message);
    start.front = front->get();
    auto engine = k->open(start);
    check(engine.has_value(), engine ? "the engine opens" : engine.error().message);
    if (!engine) return;

    if (shown) {
        const auto seen = (*engine)->prepare(**shown, true);
        check(seen.has_value(), seen ? "the engine reads the frames it wants" : seen.error().message);
        const auto unseen = (*engine)->prepare(**shown, false);
        check(!unseen, "a frame that is not there");
    }

    // Whether the display has been kept on for that many pieces of work. A request's ends a moment after its done().
    const auto kept_on = [&](int times) {
        std::string calls = "\"display\":\"";
        for (int i = 0; i < times; ++i) calls += "+120";
        calls += "\"}";
        for (int i = 0; i < 400 && !(*engine)->extras().ends_with(calls); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return (*engine)->extras().ends_with(calls);
    };

    Request r;
    r.prompt = prompt->get();
    TestSink none;
    const auto refused_request = (*engine)->submit(r, &none);
    check(!refused_request && refused_request.error().message == "max_tokens is 0" && !none.over, "a request that is refused");
    r.max_tokens = 1;
    TestSink small;
    const auto small_id = (*engine)->submit(r, &small);
    check(small_id.has_value(), small_id ? "a request with nothing but the necessary" : small_id.error().message);
    if (small_id) small.wait();
    check(small.logprobs.empty() && same(small.ids, {1, 2}) && kept_on(5), "its tokens");

    const std::vector<int32_t> behind{7, 8}, stops{33};
    r.max_tokens = 11, r.more = behind, r.sampling = kSampling, r.stop_ids = stops, r.top_logprobs = 2;
    r.think_budget = 21, r.think_loop = 22, r.cache_salt = "salt", r.cache = false, r.one_call = true, r.watched = false;
    r.grammar = std::make_shared<TestGrammar>(), r.grammar_start = GrammarStart::trigger, r.grammar_trigger = 44;
    const std::vector<int32_t> expected{55, 56};
    r.prediction = expected;
    TestSink sink;
    const auto id = (*engine)->submit(r, &sink);
    r.grammar.reset();
    check(id && *id == 0x100000001ull, id ? "a request with every field" : id.error().message);
    if (id) sink.wait();
    check(sink.p.total == 100 && sink.p.cached == 40 && sink.p.processed == 60 && sink.p.ms == 1.5, "progress");
    check(sink.logprobs == std::vector<float>{-0.25f, -0.5f, -1.5f, -0.75f, -1.5f, -2.5f} &&
              sink.alternatives == std::vector<int32_t>{1, 2, 2, 3},
          "log probabilities");
    const Finish& end = sink.f;
    check(end.reason == FinishReason::length, "the grammar, used from the kernel: " + (sink.error.empty() ? "right" : sink.error));
    check(end.slot == 1 && end.prompt_tokens == 100 && end.cached_tokens == 40 && end.written == 2 && end.decoded == 3 &&
              end.drafted == 4 && end.drafts_kept == 5 && end.prediction_kept == 6 && end.prompt_ms == 7.5 && end.write_ms == 8.5,
          "the finish");

    const Status s = (*engine)->status();
    check(s.failed && s.rounds == uint64_t{1} << 40 && s.context == 11 && s.queued == 12 && s.conversations == 13 &&
              s.lookups == 14 && s.hits == 15 && s.tokens_reused == 16 && s.evictions == 17 && s.slots.size() == 2,
          "the status");
    const Slot& w = s.slots.at(0);
    check(w.state == SlotState::writing && w.request == 1 && w.prompt_tokens == 2 && w.read == 3 && w.cached == 4 &&
              w.written == 5 && w.max_tokens == 6 && w.context_used == 7 && w.drafted == 8 && w.drafts_kept == 9 &&
              w.first_token_s == 0.5 && w.prompt_ms == 1.5 && w.tokens_per_s == 2.5f && w.read_ms == 3.5 && w.tokens_per_round == 4.5f &&
              s.slots[1].first_token_s == -1,
          "a slot");
    (*engine)->cancel(77);
    check(kept_on(6), "the display is kept on while the engine loads, prepares and has a request");
    const std::string worked = "+120+120+120+120+120+120";
    check((*engine)->extras() == "{\"cancelled\":77,\"display\":\"" + worked + "\"}" && (*engine)->trim(10) == 5,
          "cancel, extras, trim");
    std::vector<Route> routes;
    check((*engine)->routes(3, 2, routes) == 5 && routes.size() == 2 && routes[1].seq == 5 && routes[1].request == 5 &&
              routes[1].slot == 1 && routes[1].token == 9 && routes[1].experts == std::vector<uint16_t>{5, 1, 2, 3, 4, 5},
          "routes");

    engine->reset();
    start.display_may_sleep = true;
    engine = k->open(start);
    check(engine && (*engine)->extras() == "{\"cancelled\":0,\"display\":\"" + worked + "+0\"}",
          "the display is let go when the engine closes, and left alone when it may sleep");
    if (!engine) return;
    k.reset();   // the file stays loaded for the engine
    engine->reset();
    check(g_grammars == 0, "the grammar is let go");
}

}  // namespace

int main() {
    refused();
    the_mirror();
    if (g_failed) std::printf("%d checks FAILED\n", g_failed);
    else std::printf("all checks passed\n");
    return g_failed ? 1 : 0;
}
