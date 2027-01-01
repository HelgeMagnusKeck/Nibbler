// mirror.cpp - the kernel of the border test. It checks everything it is given against values.h and answers with values
// the test knows; what does not match becomes an error, which the test then reports.
#include <mutex>
#include <string>
#include <thread>

#include "tests/border/values.h"

namespace border_test {
namespace {

constexpr Option kOptions[] = {
    Option{"flag", "aFlag", "a flag", OptionKind::flag, "on"}.titled("A title"),
    Option{"count", "aCount", "a number", OptionKind::integer, "", "", true}.under("flag"),
    {"choice", "aChoice", "a choice", OptionKind::choice, "x", "x|y"},
};
constexpr int32_t kEnd[] = {5, 6}, kWrap[] = {1, 2, 3};
constexpr std::string_view kEfforts[] = {"low", "high"};
constexpr std::string_view kTokens[] = {"zero", "\xFF", "two"};

constexpr int32_t kOpening[] = {40, 41};
const CallFormat kCalls = {30, 31, "a ", " b", CallFormat::Arguments::blocks, "c ", " d", " e", " f", kOpening};

struct MirrorPrompt : Prompt {
    std::string text_copy, effort_copy = "high";
    std::vector<int32_t> ids_copy, after{8, 9};
    const Media* video = nullptr;
    std::string seen;   // what prepare() read
};

struct MirrorParser final : Parser {
    std::string held;
    bool push(int32_t id, std::vector<Event>& events) override {
        held = "piece " + std::to_string(id);
        events.push_back({EventKind::reasoning, held});
        events.push_back({EventKind::content, "c"});
        events.push_back({EventKind::tool_start, "", "f", "", 3});
        events.push_back({EventKind::tool_args, "{", "", "", 3});
        events.push_back({EventKind::tool_end, "{}", "f", "<f>{}</f>", 3, true});
        return id == 5;
    }
    void finish(std::vector<Event>& events) override { events.push_back({EventKind::tool_end, "{", "g", "<g>{", 4, false}); }
    bool thinking() const override { return held != "piece 5"; }
};

struct MirrorFront final : Front {
    Facts f;
    MirrorFront() {
        f.model_id = "mirror", f.vocab = 70, f.max_context = 1234;
        f.end_ids = kEnd, f.think_open = 10, f.think_close = 3, f.wrap_up = kWrap, f.efforts = kEfforts;
        f.sampling = kSampling, f.route_layers = 2, f.route_experts = 16, f.route_top_k = 3, f.calls = kCalls;
    }
    const Facts& facts() const override { return f; }
    Result<std::unique_ptr<Prompt>> chat(std::string_view request, const RenderOptions& o) const override {
        if (request.empty()) return fail("an empty request");
        auto p = std::make_unique<MirrorPrompt>();
        p->text_copy = std::string(request) + (o.open_reply ? " open" : " shut") + (o.grammar_writes_calls ? " g" : "");
        if (!o.media.empty()) {
            const Media& a = *o.media[0];
            const Media& b = *o.media.back();
            if (o.media.size() != 2 || a.kind != MediaKind::picture || a.width != 640 || a.height != 480 || a.frames != 1 ||
                b.kind != MediaKind::video || b.content != 0xABCDEF0123456789ull || b.width != 2 || b.height != 1 ||
                b.frames != 3 || b.fps != 1.5)
                return fail(Fault::broken, "the media");
            p->video = &b;
        }
        p->ids_copy = {1, 2, 4};
        p->ids = p->ids_copy, p->after_thinking = p->after, p->thinking = true, p->may_think = true, p->effort = p->effort_copy;
        if (o.want_text) p->text = p->text_copy;
        return p;
    }
    Result<std::unique_ptr<Prompt>> prompt(std::string_view text, bool special) const override {
        auto p = std::make_unique<MirrorPrompt>();
        p->ids_copy = {static_cast<int32_t>(text.size()), special ? 1 : 0};
        p->ids = p->ids_copy;
        return p;
    }
    Result<std::unique_ptr<Prompt>> prompt(std::span<const int32_t> ids) const override {
        auto p = std::make_unique<MirrorPrompt>();
        p->ids_copy.assign(ids.begin(), ids.end());
        p->ids = p->ids_copy;
        return p;
    }
    std::unique_ptr<Parser> parser(const Prompt& p) const override {
        return static_cast<const MirrorPrompt&>(p).ids_copy.size() == 3 ? std::make_unique<MirrorParser>() : nullptr;
    }
    void encode(std::string_view text, bool special, std::vector<int32_t>& ids) const override {
        ids.insert(ids.end(), {static_cast<int32_t>(text.size()), special ? 1 : 0});
    }
    std::string_view token_bytes(int32_t id) const override {
        return id >= 0 && id < 3 ? kTokens[id] : std::string_view();
    }
    bool special(int32_t id) const override { return id == 2; }
};

// Runs the grammar as an engine would and says what went wrong.
std::string try_grammar(const Grammar& g) {
    const auto s = g.start();
    std::vector<uint32_t> bits(3, 0);
    std::vector<int32_t> list;
    if (s->fill(bits, list, 8) != 2 || list != std::vector<int32_t>{4, 65}) return "the short list";
    if (s->accept(9) || !s->accept(4) || s->done()) return "accept";
    if (s->fill(bits, list, 1) != -1 || bits[0] != 1u << 4 || bits[2] != 1u << 1) return "the bits";
    if (!s->accept(65) || !s->done()) return "done";
    s->rollback(1);
    if (s->done()) return "rollback";
    return "";
}

// The calls of keep_display(): "+" for on, the seconds for off.
std::mutex g_display_mutex;
std::string g_display;
void keep_display(bool on, int32_t linger_s) {
    std::lock_guard lock(g_display_mutex);
    g_display += on ? "+" : std::to_string(linger_s);
}

struct MirrorEngine final : Engine {
    std::thread thread;
    ~MirrorEngine() override {
        if (thread.joinable()) thread.join();
    }
    Result<uint64_t> submit(const Request& r, Sink* sink) override {
        if (r.max_tokens == 0) return fail("max_tokens is 0");
        if (static_cast<const MirrorPrompt&>(*r.prompt).ids_copy.size() != 3) return fail("not my prompt");
        const bool full = r.max_tokens == 11;   // else a request with nothing but the necessary
        const bool ok = full ? same(r.more, {7, 8}) && same(r.sampling, kSampling) && same(r.stop_ids, {33}) &&
                                   r.top_logprobs == 2 && r.think_budget == 21 && r.think_loop == 22 &&
                                   r.cache_salt == "salt" && !r.cache && r.one_call && !r.watched &&
                                   r.grammar_start == GrammarStart::trigger && r.grammar_trigger == 44 && same(r.prediction, {55, 56})
                             : r.more.empty() && r.stop_ids.empty() && r.top_logprobs == -1 && r.think_budget == 0 &&
                                   r.think_loop == 0 && r.cache_salt.empty() && r.cache && !r.one_call && r.watched &&
                                   !r.grammar && r.prediction.empty();
        if (!ok) return fail("a field of the request is wrong");
        if (thread.joinable()) thread.join();
        // The grammar is held by the engine, not by the caller.
        thread = std::thread([sink, grammar = r.grammar, full] {
            const std::string wrong = grammar ? try_grammar(*grammar) : "";
            sink->progress({100, 40, 60, 1.5});
            const NibAlternative top[] = {{1, -0.5f}, {2, -1.5f}, {3, -2.5f}};
            const TokenInfo info[] = {{-0.25f, {top, 2}}, {-0.75f, {top + 1, 2}}};
            const int32_t ids[] = {1, 2};
            sink->tokens(ids, full ? std::span<const TokenInfo>(info) : std::span<const TokenInfo>());
            const Finish f{wrong.empty() ? FinishReason::length : FinishReason::failed, 1, 100, 40, 2, 3, 4, 5, 6, 7.5, 8.5, wrong};
            sink->done(f);
        });
        return 0x100000001ull;
    }
    Result<> prepare(Prompt& prompt, bool cache) override {
        auto& p = static_cast<MirrorPrompt&>(prompt);
        const int64_t which[] = {0, 2}, none[] = {7};
        NIBBLER_TRY(p.video->read(which, [&](std::span<const uint8_t> rgb) {
            for (const uint8_t b : rgb) p.seen += static_cast<char>('0' + b);
        }));
        if (p.seen != "000000222222") return fail(Fault::broken, "the frames are {}", p.seen);
        return cache ? Result<>() : p.video->read(none, [](auto) {});
    }
    uint64_t cancelled = 0;
    void cancel(uint64_t request) override { cancelled = request; }
    Status status() const override {
        Status s;
        s.failed = true, s.rounds = uint64_t{1} << 40, s.context = 11, s.queued = 12;
        s.conversations = 13, s.lookups = 14, s.hits = 15, s.tokens_reused = 16, s.evictions = 17;
        s.slots.push_back({SlotState::writing, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0.5, 1.5, 2.5f, 3.5, 4.5f});
        s.slots.push_back({});
        return s;
    }
    std::string extras() const override {
        std::lock_guard lock(g_display_mutex);
        return "{\"cancelled\":" + std::to_string(cancelled) + ",\"display\":\"" + g_display + "\"}";
    }
    uint64_t trim(uint64_t bytes) override { return bytes / 2; }
    uint64_t routes(uint64_t since, size_t most, std::vector<Route>& out) const override {
        for (size_t i = 0; i < most; ++i) {
            const auto k = static_cast<uint16_t>(++since);
            out.push_back({since, 5, 1, 9, {k, 1, 2, 3, 4, 5}});
        }
        return since;
    }
};

Result<> check(const Start& s) {
    const Options& o = *s.options;
    if (s.folder != kFolder || s.store != kStore || s.pool != kPool) return fail("folder, store or pool");
    if (!s.device || s.device->arch != "gfx1" || s.device->units != 48) return fail("the device");
    if (o.flag("flag") || o.integer("count") != 1 || o.text("choice") != "x" || o.is_set("choice")) return fail("the options");
    if (s.host->version() != "the server") return fail("the host's version");
    return {};
}

// The first GPU it is given is one it does not run on.
Result<Device> start_gpu(Host* host) {
    static int calls = 0;
    host->log(Host::Level::info, "the GPU starts");
    return Device{.arch = calls++ == 0 ? "gfx0" : "gfx1", .name = "a GPU", .units = 48};
}
Result<Memory> memory() { return kMemory; }
Result<Gpu::Held> held() { return Gpu::Held{kHeld, true}; }
constexpr Gpu kGpu{"amd", start_gpu, memory, held, keep_display};

Result<> runs_on(const Device& d) {
    if (d.arch == "gfx1") return {};
    return fail("this kernel needs gfx1, and {} is {}", d.name, d.arch);
}
Result<Model> probe(std::string_view folder) {
    if (folder != kFolder) return fail("not my folder");
    return Model{"mirror", 1234};
}
Result<std::unique_ptr<Front>> front(const Start& s) {
    if (s.folder != kFolder) return fail("not my folder");
    if (s.options->integer("count") != 1) return fail("the options");
    s.host->log(Host::Level::warning, "a line");
    return std::make_unique<MirrorFront>();
}
Result<Need> plan(const Start& s) {
    NIBBLER_TRY(check(s));
    if (s.freed && !same(*s.freed, kFreed)) return fail("what is freed");
    Need n{1, 2, 3, 4, 5, 6, 7, 8.5, {true, false, true, false, true, false, true, false}, s.freed ? "{\"a\":2}" : "{\"a\":1}"};
    return n;
}
Result<std::unique_ptr<Engine>> open(const Start& s) {
    NIBBLER_TRY(check(s));
    if (static_cast<const MirrorFront*>(s.front)->f.vocab != 70) return fail("not my front");
    return std::make_unique<MirrorEngine>();
}

const Kernel kernel = {"mirror", "1.2.3", "abc", kOptions, &kGpu, runs_on, probe, front, plan, open};

}  // namespace
}  // namespace border_test

NIBBLER_KERNEL(border_test::kernel)
