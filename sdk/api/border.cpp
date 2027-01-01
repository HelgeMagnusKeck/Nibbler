// border.cpp - the kernel's half of the border: the table of plain C functions (border.h) that calls the kernel's own
// classes (kernel.h). Nothing here decides anything; it translates, and it turns C++ exceptions into error sentences.
#include <atomic>
#include <exception>
#include <mutex>

#include "sdk/api/convert.h"

using namespace nibbler;
namespace nd = nibbler::detail;

namespace {

// A picture or video of the server's.
class MediaProxy final : public Media {
public:
    explicit MediaProxy(const NibMedia& m) : m_(m) {
        kind = m.video ? MediaKind::video : MediaKind::picture;
        content = m.content, width = m.width, height = m.height, frames = m.frames, fps = m.fps;
    }
    Result<> read(std::span<const int64_t> numbers,
                  const std::function<void(std::span<const uint8_t>)>& frame) const override {
        const NibFrames to{const_cast<void*>(static_cast<const void*>(&frame)), [](void* f, const uint8_t* rgb, size_t size) {
                               (*static_cast<const std::function<void(std::span<const uint8_t>)>*>(f))({rgb, size});
                           }};
        Error error{"the picture could not be read"};
        if (!m_.read(m_.media, numbers.data(), numbers.size(), to, nd::into(error)))
            return std::unexpected(std::move(error));
        return {};
    }

private:
    NibMedia m_;
};

}  // namespace

// The objects behind the server's handles.
struct NibPrompt {
    std::vector<std::unique_ptr<MediaProxy>> media;   // the prompt may point to them
    std::unique_ptr<Prompt> prompt;
};
struct NibParser {
    std::unique_ptr<Parser> parser;
    std::vector<Event> events;   // kept, so that a token of plain text allocates nothing
};

namespace {

const Kernel* g_kernel = nullptr;   // the one kernel of this file

class HostProxy final : public Host {
public:
    explicit HostProxy(const NibHost* h) : h_(nd::take(h)), version_(nd::view(h_.version)) {}
    void log(Level level, std::string_view line) override {
        if (h_.log) h_.log(h_.user, static_cast<int32_t>(level), nd::str(line));
    }
    std::string_view version() const override { return version_; }

private:
    NibHost h_;
    std::string version_;
};

class TurnsProxy final : public Turns {
public:
    explicit TurnsProxy(const NibTurns* t) : t_(nd::take(t)) {}
    void take() override { t_.take(t_.user); }
    bool try_take() override { return t_.try_take(t_.user) != 0; }
    void give() override { t_.give(t_.user); }
    void pass() override { t_.pass(t_.user); }
    bool wanted() const override { return t_.wanted(t_.user) != 0; }

private:
    NibTurns t_;
};

// The display stays on this long after the last work, so that it does not turn off between the requests of one task.
constexpr int32_t kDisplayLinger = 120;   // seconds

std::mutex g_work_mutex;
int g_works = 0;   // in this file, by all its engines

// Lives as long as a piece of an engine's work, and keeps the display on meanwhile (Gpu::keep_display).
class Work {
public:
    Work(bool keeps_display, int32_t linger)
        : keep_(keeps_display && g_kernel->gpu ? g_kernel->gpu->keep_display : nullptr), linger_(linger) {
        if (!keep_) return;
        std::lock_guard lock(g_work_mutex);
        if (g_works++ == 0) keep_(true, 0);
    }
    ~Work() {
        if (!keep_) return;
        std::lock_guard lock(g_work_mutex);
        if (--g_works == 0) keep_(false, linger_);
    }
    Work(const Work&) = delete;
    Work& operator=(const Work&) = delete;
    void linger(int32_t seconds) { linger_ = seconds; }

private:
    void (*keep_)(bool, int32_t);
    int32_t linger_;
};

// Runs f; an exception becomes an error sentence and `otherwise`.
template <class R, class F>
R guarded(NibError error, R otherwise, F&& f) noexcept {
    try {
        return f();
    } catch (const std::exception& e) {
        nd::put(error, {e.what(), Fault::broken});
    } catch (...) {
        nd::put(error, {"the kernel failed with an unknown exception", Fault::broken});
    }
    return otherwise;
}

}  // namespace

struct NibFront {
    // what the front's Start points to, for as long as the front lives
    HostProxy host;
    std::string folder;
    Options options;
    std::unique_ptr<Front> front;
    // the facts in the border's form
    std::vector<NibStr> efforts;
    NibSampling sampling{};
    NibCalls calls{};
    NibFacts facts{};
};
struct NibEngine {
    // what the engine's Start points to, for as long as the engine lives
    HostProxy host;
    std::string folder, store;
    Options options;
    std::unique_ptr<TurnsProxy> turns;
    HeldMemory freed;
    bool keeps_display = false;
    std::unique_ptr<Engine> engine;
};

namespace {

// ---- grammar and sink: the server's objects as the kernel's classes ------------------------------------------------

class StateProxy final : public GrammarState {
public:
    StateProxy(const NibGrammar& g, void* state) : g_(g), state_(state) {}
    ~StateProxy() override { g_.state_close(state_); }
    bool accept(int32_t id) override { return g_.accept(state_, id) != 0; }
    void rollback(int32_t count) override { g_.rollback(state_, count); }
    int32_t fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int32_t cap) override {
        list.resize(static_cast<size_t>(cap));
        const int32_t n = g_.fill(state_, bits.data(), bits.size(), list.data(), cap);
        list.resize(static_cast<size_t>(n > 0 ? n : 0));
        return n;
    }
    bool done() const override { return g_.done(state_) != 0; }

private:
    NibGrammar g_;
    void* state_;
};

class GrammarProxy final : public Grammar {
public:
    explicit GrammarProxy(const NibGrammar& g) : g_(g) { g_.hold(g_.grammar); }
    ~GrammarProxy() override { g_.release(g_.grammar); }
    GrammarProxy(const GrammarProxy&) = delete;
    GrammarProxy& operator=(const GrammarProxy&) = delete;
    std::unique_ptr<GrammarState> start() const override {
        return std::make_unique<StateProxy>(g_, g_.state_open(g_.grammar));
    }

private:
    NibGrammar g_;
};

// One per request; deletes itself after done(), when the engine has let go of it.
class SinkProxy final : public Sink {
public:
    SinkProxy(const NibSink* s, bool keeps_display) : work_(keeps_display, kDisplayLinger), s_(nd::take(s)) {}
    void progress(const Progress& p) override {
        if (!s_.progress) return;
        const NibProgress b{sizeof b, p.total, p.cached, p.processed, p.ms};
        s_.progress(s_.user, &b);
    }
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) override {
        info_.clear();
        for (const TokenInfo& i : info) info_.push_back({sizeof(NibTokenInfo), i.logprob, i.top.data(), i.top.size()});
        s_.tokens(s_.user, ids.data(), ids.size(), info_.empty() ? nullptr : info_.data());
    }
    void done(const Finish& f) override {
        const NibFinish b{sizeof b,       static_cast<int32_t>(f.reason), f.slot,        f.prompt_tokens,
                          f.cached_tokens, f.written,   f.decoded,       f.drafted,     f.drafts_kept,
                          f.prediction_kept, f.prompt_ms, f.write_ms,    nd::str(f.error)};
        const NibSink s = s_;
        s.done(s.user, &b);
        delete this;
    }

private:
    Work work_;   // the request's
    NibSink s_;
    std::vector<NibTokenInfo> info_;
};

// ---- the functions of the table ------------------------------------------------------------------------------------

// The GPU this file has started; its first start sets it, and plans on other threads read it.
Device g_device;
std::atomic<const Device*> g_started{nullptr};

int32_t gpu_start(const NibHost* h, NibError why) {
    return guarded(why, 0, [&] {
        if (!g_kernel->gpu) return 1;
        HostProxy host(h);
        auto d = g_kernel->gpu->start(&host);
        if (!d) return nd::put(why, d.error()), 0;
        if (g_kernel->runs_on)
            if (const auto r = g_kernel->runs_on(*d); !r) return nd::put(why, r.error()), 0;
        if (!g_started) g_device = std::move(*d), g_started = &g_device;
        return 1;
    });
}

int32_t gpu_memory(NibMemory* memory) {
    return guarded(NibError{}, 0, [&] {
        if (!g_kernel->gpu || !g_kernel->gpu->memory) return 0;
        const auto m = g_kernel->gpu->memory();
        if (m) nd::give(memory, nd::border(*m));
        return m ? 1 : 0;
    });
}

int32_t gpu_held(NibHeld* held) {
    return guarded(NibError{}, 0, [&] {
        if (!g_started || !g_kernel->gpu->held) return 0;
        const auto h = g_kernel->gpu->held();
        if (h) nd::give(held, nd::border(h->memory, h->process));
        return h ? 1 : 0;
    });
}

int32_t probe(NibStr folder, NibModel* model, NibError why) {
    return guarded(why, 0, [&] {
        const auto r = g_kernel->probe(nd::view(folder));
        if (!r) nd::put(why, r.error());
        else nd::give(model, NibModel{sizeof(NibModel), r->max_context, nd::str(r->id)});
        return r ? 1 : 0;
    });
}

// What the user has set, into `options`; false and an error for a setting that does not fit.
bool read_settings(const NibOpen& o, Options& options, NibError error) {
    options = Options(g_kernel->options);
    const NibSetting* s = o.settings;
    for (size_t i = 0; i < o.setting_count; ++i, s = nd::next(s))
        if (const auto r = options.set(nd::view(s->name), nd::view(s->value)); !r) return nd::put(error, r.error()), false;
    return true;
}

NibFront* front_open(const NibOpen* open, NibError error) {
    return guarded(error, static_cast<NibFront*>(nullptr), [&]() -> NibFront* {
        const NibOpen o = nd::take(open);
        auto f = std::unique_ptr<NibFront>(new NibFront{.host = HostProxy(o.host)});
        f->folder = nd::view(o.folder);
        if (!read_settings(o, f->options, error)) return nullptr;
        auto r = g_kernel->front({.folder = f->folder, .options = &f->options, .host = &f->host});
        if (!r) return nd::put(error, r.error()), nullptr;
        f->front = std::move(*r);
        const Facts& x = f->front->facts();
        for (const std::string_view e : x.efforts) f->efforts.push_back(nd::str(e));
        f->sampling = nd::border(x.sampling), f->calls = nd::border(x.calls);
        f->facts = {sizeof(NibFacts), x.vocab, nd::str(x.model_id), x.max_context, nd::ids(x.end_ids), x.think_open,
                    x.think_close, nd::ids(x.wrap_up), f->efforts.data(), f->efforts.size(), &f->sampling, x.route_layers,
                    x.route_experts, x.route_top_k, &f->calls};
        return f.release();
    });
}
void front_close(NibFront* f) { delete f; }

void front_facts(const NibFront* front, NibFacts* out) { nd::give(out, front->facts); }

NibPrompt* wrap(Result<std::unique_ptr<Prompt>> r, NibError error) {
    if (!r) return nd::put(error, r.error()), nullptr;
    return new NibPrompt{{}, std::move(*r)};
}

NibPrompt* prompt_chat(const NibFront* front, NibStr request, const NibRender* render, NibError error) {
    return guarded(error, static_cast<NibPrompt*>(nullptr), [&] {
        const NibRender o = nd::take(render);
        std::vector<std::unique_ptr<MediaProxy>> media;
        std::vector<const Media*> list;
        const NibMedia* m = o.media;
        for (size_t i = 0; i < o.media_count; ++i, m = nd::next(m))
            list.push_back(media.emplace_back(std::make_unique<MediaProxy>(nd::take(m))).get());
        NibPrompt* p = wrap(front->front->chat(nd::view(request), {o.open_reply != 0, o.want_text != 0,
                                                                   o.grammar_writes_calls != 0, list}),
                            error);
        if (p) p->media = std::move(media);
        return p;
    });
}
NibPrompt* prompt_text(const NibFront* front, NibStr text, int32_t special, NibError error) {
    return guarded(error, static_cast<NibPrompt*>(nullptr),
                   [&] { return wrap(front->front->prompt(nd::view(text), special != 0), error); });
}
NibPrompt* prompt_ids(const NibFront* front, NibIds ids, NibError error) {
    return guarded(error, static_cast<NibPrompt*>(nullptr),
                   [&] { return wrap(front->front->prompt(nd::view(ids)), error); });
}
void prompt_view(const NibPrompt* prompt, NibPromptView* view) {
    const Prompt& p = *prompt->prompt;
    nd::give(view, NibPromptView{sizeof(NibPromptView), p.thinking, nd::ids(p.ids), nd::ids(p.after_thinking),
                                 nd::str(p.effort), nd::str(p.text), p.may_think});
}
void prompt_close(NibPrompt* prompt) { delete prompt; }

void encode(const NibFront* front, NibStr text, int32_t special, NibIdsOut out) {
    guarded(NibError{}, 0, [&] {
        std::vector<int32_t> ids;
        front->front->encode(nd::view(text), special != 0, ids);
        out.put(out.to, ids.data(), ids.size());
        return 0;
    });
}
NibStr token_bytes(const NibFront* front, int32_t id) { return nd::str(front->front->token_bytes(id)); }
int32_t token_special(const NibFront* front, int32_t id) { return front->front->special(id); }

NibParser* parser_open(const NibFront* front, const NibPrompt* prompt) {
    return guarded(NibError{}, static_cast<NibParser*>(nullptr),
                   [&] { return new NibParser{front->front->parser(*prompt->prompt), {}}; });
}
void parser_close(NibParser* parser) { delete parser; }

void send(const std::vector<Event>& events, NibEvents to) {
    for (const Event& e : events) {
        const NibEvent b{sizeof b, static_cast<int32_t>(e.kind), nd::str(e.text), nd::str(e.name), e.call, e.complete, nd::str(e.raw)};
        to.put(to.to, &b);
    }
}
int32_t parser_push(NibParser* parser, int32_t id, NibEvents to) {
    return guarded(NibError{}, 1, [&] {
        parser->events.clear();
        const bool over = parser->parser->push(id, parser->events);
        send(parser->events, to);
        return (over ? 1 : 0) | (parser->parser->thinking() ? 2 : 0);
    });
}
void parser_finish(NibParser* parser, NibEvents to) {
    guarded(NibError{}, 0, [&] {
        parser->events.clear();
        parser->parser->finish(parser->events);
        send(parser->events, to);
        return 0;
    });
}

// The start's parts that outlive the call, into `e`; false and an error for a setting that does not fit.
bool keep(const NibOpen& o, NibEngine& e, NibError error) {
    e.folder = nd::view(o.folder), e.store = nd::view(o.store);
    if (o.turns) e.turns = std::make_unique<TurnsProxy>(o.turns);
    if (o.freed) e.freed = nd::held(nd::take(o.freed));
    e.keeps_display = !o.display_may_sleep;
    return read_settings(o, e.options, error);
}
Start start_of(const NibOpen& o, NibEngine& e) {
    return {e.folder, &e.options, g_started, o.front ? o.front->front.get() : nullptr,
            &e.host,  o.pool,     e.store, e.turns.get(), o.freed ? &e.freed : nullptr,
            o.display_may_sleep != 0};
}

int32_t plan(const NibOpen* open, NibNeed* need, NibOut detail, NibError error) {
    return guarded(error, 0, [&] {
        const NibOpen o = nd::take(open);
        NibEngine e{.host = HostProxy(o.host)};
        if (!keep(o, e, error)) return 0;
        const auto r = g_kernel->plan(start_of(o, e));
        if (!r) return nd::put(error, r.error()), 0;
        nd::give(need, NibNeed{sizeof(NibNeed), nd::border(r->abilities), r->device_fixed, r->pool_min, r->pool_want,
                               r->pool_per_token, r->pinned, r->context, r->slots, r->load_seconds});
        nd::put(detail, r->detail.empty() ? "{}" : r->detail);
        return 1;
    });
}

NibEngine* engine_open(const NibOpen* open, NibError error) {
    return guarded(error, static_cast<NibEngine*>(nullptr), [&]() -> NibEngine* {
        const NibOpen o = nd::take(open);
        auto e = std::unique_ptr<NibEngine>(new NibEngine{.host = HostProxy(o.host)});
        if (!keep(o, *e, error)) return nullptr;
        Work loading(e->keeps_display, 0);
        auto r = g_kernel->open(start_of(o, *e));
        if (!r) return nd::put(error, r.error()), nullptr;
        e->engine = std::move(*r);
        loading.linger(kDisplayLinger);
        return e.release();
    });
}
void engine_close(NibEngine* e) {
    const Work closing(e->keeps_display, 0);
    delete e;
}

int32_t prepare(NibEngine* engine, NibPrompt* prompt, int32_t cache, NibError error) {
    return guarded(error, 0, [&] {
        const Work preparing(engine->keeps_display, kDisplayLinger);
        const auto r = engine->engine->prepare(*prompt->prompt, cache != 0);
        if (!r) nd::put(error, r.error());
        return r ? 1 : 0;
    });
}

uint64_t submit(NibEngine* engine, const NibRequest* request, const NibSink* sink, NibError error) {
    return guarded(error, uint64_t{0}, [&]() -> uint64_t {
        const NibRequest q = nd::take(request);
        Request r;
        r.prompt = q.prompt->prompt.get();
        r.more = nd::view(q.more);
        r.max_tokens = q.max_tokens;
        r.sampling = nd::sampling(q.sampling);
        r.stop_ids = nd::view(q.stop_ids);
        r.top_logprobs = q.top_logprobs;
        r.think_budget = q.think_budget, r.think_loop = q.think_loop;
        r.cache_salt = nd::view(q.cache_salt);
        r.cache = !q.no_cache, r.one_call = q.one_call != 0, r.watched = q.watched != 0;
        if (q.grammar) {
            const NibGrammar g = nd::take(q.grammar);
            r.grammar = std::make_shared<GrammarProxy>(g);
            r.grammar_start = static_cast<GrammarStart>(g.start), r.grammar_trigger = g.trigger;
        }
        r.prediction = nd::view(q.prediction);
        auto to = std::make_unique<SinkProxy>(sink, engine->keeps_display);
        const auto id = engine->engine->submit(r, to.get());
        if (!id) return nd::put(error, id.error()), 0;
        to.release();   // it is the engine's now and ends with done()
        return *id;
    });
}
void cancel(NibEngine* engine, uint64_t request) { engine->engine->cancel(request); }

void status(const NibEngine* engine, NibStatus* out, NibSlots slots) {
    guarded(NibError{}, 0, [&] {
        const Status s = engine->engine->status();
        nd::give(out, NibStatus{sizeof(NibStatus), s.failed, s.rounds, s.context, static_cast<int32_t>(s.slots.size()),
                                s.queued, s.conversations, s.lookups, s.hits, s.tokens_reused, s.evictions});
        for (const Slot& x : s.slots) {
            const NibSlot b{sizeof b,  static_cast<int32_t>(x.state), x.request, x.prompt_tokens, x.read, x.cached,
                            x.written, x.max_tokens, x.context_used, x.drafted, x.drafts_kept, x.first_token_s, x.prompt_ms,
                            x.tokens_per_s, x.tokens_per_round, x.read_ms};
            if (slots.put) slots.put(slots.to, &b);
        }
        return 0;
    });
}
void extras(const NibEngine* engine, NibOut json) {
    guarded(NibError{}, 0, [&] { return nd::put(json, engine->engine->extras()), 0; });
}
uint64_t trim(NibEngine* engine, uint64_t bytes) {
    return guarded(NibError{}, uint64_t{0}, [&] { return engine->engine->trim(bytes); });
}
uint64_t routes(const NibEngine* engine, uint64_t since, size_t most, NibRoutes to) {
    return guarded(NibError{}, since, [&] {
        std::vector<Route> out;
        const uint64_t seq = engine->engine->routes(since, most, out);
        for (const Route& r : out) {
            const NibRoute b{sizeof b, r.slot, r.token, r.seq, r.request, r.experts.data()};
            to.put(to.to, &b);
        }
        return seq;
    });
}

}  // namespace

namespace nibbler {

const NibKernel* border(const Kernel& k) {
    static const std::vector<NibOption> options = [&] {
        std::vector<NibOption> out;
        for (const Option& o : k.options)
            out.push_back({sizeof(NibOption), static_cast<int32_t>(o.kind), nd::str(o.name), nd::str(o.key), nd::str(o.help),
                           nd::str(o.def), nd::str(o.choices), o.changes_output, nd::str(o.title),
                           nd::str(o.section)});
        return out;
    }();
    static const NibKernel table = [&] {
        g_kernel = &k;
        NibKernel t{};
        t.size = sizeof t, t.api = NIB_API;
        t.name = nd::str(k.name), t.version = nd::str(k.version), t.commit = nd::str(k.commit);
        if (k.gpu) t.gpu = nd::str(k.gpu->maker);
        t.options = options.data(), t.option_count = options.size();
        t.gpu_start = gpu_start, t.gpu_memory = gpu_memory, t.gpu_held = gpu_held, t.probe = probe;
        t.front_open = front_open, t.front_close = front_close, t.front_facts = front_facts;
        t.prompt_chat = prompt_chat, t.prompt_text = prompt_text, t.prompt_ids = prompt_ids;
        t.prompt_view = prompt_view, t.prompt_close = prompt_close;
        t.encode = encode, t.token_bytes = token_bytes, t.token_special = token_special;
        t.parser_open = parser_open, t.parser_close = parser_close;
        t.parser_push = parser_push, t.parser_finish = parser_finish;
        t.plan = plan, t.engine_open = engine_open, t.engine_close = engine_close;
        t.prepare = prepare, t.submit = submit, t.cancel = cancel, t.status = status, t.extras = extras, t.trim = trim, t.routes = routes;
        return t;
    }();
    return &table;
}

}  // namespace nibbler
