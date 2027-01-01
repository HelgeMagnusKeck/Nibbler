// kernel_file.cpp - loading a kernel file, and the classes of sdk/api/kernel.h on its table of functions. The mirror of
// sdk/api/border.cpp: nothing here decides anything beyond whether the file fits.
#include "server/models/kernel_file.h"

#include <atomic>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "sdk/api/convert.h"

namespace nibbler::models {

namespace nd = nibbler::detail;

struct KernelFile::Library {
    void* handle = nullptr;
    NibKernel table{};
    Host* host = nullptr;
    NibHost host_table{};
    std::vector<Option> options;

    Library() = default;
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
    ~Library() {
        if (!handle) return;
#ifdef _WIN32
        FreeLibrary(static_cast<HMODULE>(handle));
#else
        dlclose(handle);
#endif
    }
};

namespace {

using LibraryPtr = std::shared_ptr<const KernelFile::Library>;

// An error a kernel gave, or `otherwise` when it gave none.
std::unexpected<Error> failed(Error& error, std::string_view otherwise) {
    if (error.message.empty()) error = {std::string(otherwise), Fault::broken};
    return std::unexpected<Error>(std::move(error));
}

NibMedia media_table(const Media& m) {
    NibMedia t{};
    t.size = sizeof t;
    t.video = m.kind == MediaKind::video;
    t.content = m.content, t.width = m.width, t.height = m.height, t.frames = m.frames, t.fps = m.fps;
    t.media = &m;
    t.read = [](const void* p, const int64_t* numbers, size_t count, NibFrames to, NibError error) -> int32_t {
        const auto r = static_cast<const Media*>(p)->read(
            {numbers, count}, [&](std::span<const uint8_t> rgb) { to.put(to.to, rgb.data(), rgb.size()); });
        if (!r) nd::put(error, r.error());
        return r ? 1 : 0;
    };
    return t;
}

class PromptProxy final : public Prompt {
public:
    PromptProxy(LibraryPtr lib, NibPrompt* p, bool want_text) : lib_(std::move(lib)), p_(p) {
        NibPromptView v{};
        v.size = sizeof v;
        lib_->table.prompt_view(p_, &v);
        ids = nd::view(v.ids), after_thinking = nd::view(v.after_thinking);
        thinking = v.thinking != 0, may_think = v.may_think != 0, effort = nd::view(v.effort);
        if (want_text) text = nd::view(v.text);
    }
    ~PromptProxy() override { lib_->table.prompt_close(p_); }
    NibPrompt* handle() const { return p_; }

private:
    LibraryPtr lib_;
    NibPrompt* p_;
};

class ParserProxy final : public Parser {
public:
    ParserProxy(LibraryPtr lib, NibParser* p, bool thinking) : lib_(std::move(lib)), p_(p), thinking_(thinking) {}
    ~ParserProxy() override {
        if (p_) lib_->table.parser_close(p_);
    }
    bool push(int32_t id, std::vector<Event>& events) override {
        if (!p_) return true;
        const int32_t bits = lib_->table.parser_push(p_, id, into(events));
        thinking_ = (bits & 2) != 0;
        return (bits & 1) != 0;
    }
    void finish(std::vector<Event>& events) override {
        if (p_) lib_->table.parser_finish(p_, into(events));
    }
    bool thinking() const override { return thinking_; }

private:
    static NibEvents into(std::vector<Event>& events) {
        return {&events, [](void* to, const NibEvent* from) {
                    const NibEvent e = nd::take(from);
                    static_cast<std::vector<Event>*>(to)->push_back({static_cast<EventKind>(e.kind), nd::view(e.text),
                                                                    nd::view(e.name), nd::view(e.raw), e.call,
                                                                    e.complete != 0});
                }};
    }
    LibraryPtr lib_;
    NibParser* p_;
    bool thinking_;   // of the next token
};

class FrontProxy final : public Front {
public:
    FrontProxy(LibraryPtr lib, NibFront* f) : lib_(std::move(lib)), f_(f) {
        NibFacts x{};
        x.size = sizeof x;
        lib_->table.front_facts(f_, &x);
        for (size_t i = 0; i < x.effort_count; ++i) efforts_.push_back(nd::view(x.efforts[i]));
        facts_ = {nd::view(x.model_id), x.vocab, x.max_context, nd::view(x.end_ids), x.think_open, x.think_close,
                  nd::view(x.wrap_up), efforts_, nd::sampling(x.sampling), x.route_layers, x.route_experts, x.route_top_k,
                  nd::calls(x.calls)};
    }
    ~FrontProxy() override { lib_->table.front_close(f_); }

    const Facts& facts() const override { return facts_; }
    Result<std::unique_ptr<Prompt>> chat(std::string_view request, const RenderOptions& o) const override {
        std::vector<NibMedia> media;
        for (const Media* m : o.media) media.push_back(media_table(*m));
        const NibRender r{sizeof r, o.open_reply, o.want_text, o.grammar_writes_calls, media.data(), media.size()};
        Error error;
        return wrap(lib_->table.prompt_chat(f_, nd::str(request), &r, nd::into(error)), error, o.want_text);
    }
    Result<std::unique_ptr<Prompt>> prompt(std::string_view text, bool special) const override {
        Error error;
        return wrap(lib_->table.prompt_text(f_, nd::str(text), special, nd::into(error)), error, false);
    }
    Result<std::unique_ptr<Prompt>> prompt(std::span<const int32_t> ids) const override {
        Error error;
        return wrap(lib_->table.prompt_ids(f_, nd::ids(ids), nd::into(error)), error, false);
    }
    std::unique_ptr<Parser> parser(const Prompt& prompt) const override {
        return std::make_unique<ParserProxy>(
            lib_, lib_->table.parser_open(f_, static_cast<const PromptProxy&>(prompt).handle()), prompt.thinking);
    }
    void encode(std::string_view text, bool special, std::vector<int32_t>& ids) const override {
        lib_->table.encode(f_, nd::str(text), special, nd::into(ids));
    }
    std::string_view token_bytes(int32_t id) const override { return nd::view(lib_->table.token_bytes(f_, id)); }
    bool special(int32_t id) const override { return lib_->table.token_special(f_, id) != 0; }

    const NibFront* handle() const { return f_; }

private:
    Result<std::unique_ptr<Prompt>> wrap(NibPrompt* p, Error& error, bool want_text) const {
        if (!p) return failed(error, "the kernel could not make a prompt");
        return std::make_unique<PromptProxy>(lib_, p, want_text);
    }
    LibraryPtr lib_;
    NibFront* f_;
    std::vector<std::string_view> efforts_;
    Facts facts_;
};

// ---- the server's grammar and sink, as the kernel sees them --------------------------------------------------------

struct GrammarHandle {
    std::atomic<int32_t> users{1};
    std::shared_ptr<const Grammar> grammar;
};
struct StateHandle {
    std::unique_ptr<GrammarState> state;
    std::vector<int32_t> list;
};
StateHandle& state(void* p) { return *static_cast<StateHandle*>(p); }

void release(void* p) {
    auto* g = static_cast<GrammarHandle*>(p);
    if (g->users.fetch_sub(1, std::memory_order_acq_rel) == 1) delete g;
}

NibGrammar grammar_table(const Request& r, GrammarHandle* g) {
    NibGrammar t{};
    t.size = sizeof t;
    t.start = static_cast<int32_t>(r.grammar_start), t.trigger = r.grammar_trigger;
    t.grammar = g;
    t.hold = [](void* p) { static_cast<GrammarHandle*>(p)->users.fetch_add(1, std::memory_order_relaxed); };
    t.release = release;
    t.state_open = [](void* p) -> void* {
        return new StateHandle{static_cast<GrammarHandle*>(p)->grammar->start(), {}};
    };
    t.state_close = [](void* s) { delete &state(s); };
    t.accept = [](void* s, int32_t id) -> int32_t { return state(s).state->accept(id); };
    t.rollback = [](void* s, int32_t n) { state(s).state->rollback(n); };
    t.fill = [](void* s, uint32_t* bits, size_t words, int32_t* list, int32_t cap) -> int32_t {
        StateHandle& h = state(s);
        const int32_t n = h.state->fill({bits, words}, h.list, cap);
        if (n > 0) std::copy_n(h.list.data(), n, list);
        return n;
    };
    t.done = [](void* s) -> int32_t { return state(s).state->done(); };
    return t;
}

NibSink sink_table(Sink* sink) {
    NibSink t{};
    t.size = sizeof t, t.user = sink;
    t.progress = [](void* to, const NibProgress* from) {
        const NibProgress p = nd::take(from);
        static_cast<Sink*>(to)->progress({p.total, p.cached, p.processed, p.ms});
    };
    t.tokens = [](void* to, const int32_t* ids, size_t n, const NibTokenInfo* info) {
        thread_local std::vector<TokenInfo> infos;   // the engine's thread: no allocation once warm
        infos.clear();
        for (size_t i = 0; info && i < n; ++i, info = nd::next(info)) {
            const NibTokenInfo x = nd::take(info);
            infos.push_back({x.logprob, {x.top, x.top_count}});
        }
        static_cast<Sink*>(to)->tokens({ids, n}, infos);
    };
    t.done = [](void* to, const NibFinish* from) {
        const NibFinish f = nd::take(from);
        static_cast<Sink*>(to)->done({static_cast<FinishReason>(f.reason), f.slot, f.prompt_tokens, f.cached_tokens,
                                      f.written, f.decoded, f.drafted, f.drafts_kept, f.prediction_kept, f.prompt_ms,
                                      f.write_ms, nd::view(f.error)});
    };
    return t;
}

class EngineProxy final : public Engine {
public:
    EngineProxy(LibraryPtr lib, NibEngine* e) : lib_(std::move(lib)), e_(e) {}
    ~EngineProxy() override { lib_->table.engine_close(e_); }

    Result<> prepare(Prompt& prompt, bool cache) override {
        Error error;
        if (!lib_->table.prepare(e_, static_cast<PromptProxy&>(prompt).handle(), cache, nd::into(error)))
            return failed(error, "the engine could not read the pictures");
        return {};
    }
    Result<uint64_t> submit(const Request& r, Sink* sink) override {
        const NibSampling sampling = nd::border(r.sampling);
        const NibSink to = sink_table(sink);
        NibRequest q{};
        q.size = sizeof q;
        q.max_tokens = r.max_tokens;
        q.prompt = static_cast<const PromptProxy*>(r.prompt)->handle();
        q.more = nd::ids(r.more);
        q.sampling = &sampling;
        q.stop_ids = nd::ids(r.stop_ids);
        q.top_logprobs = r.top_logprobs;
        q.think_budget = r.think_budget, q.think_loop = r.think_loop;
        q.cache_salt = nd::str(r.cache_salt);
        q.no_cache = !r.cache, q.one_call = r.one_call, q.watched = r.watched;
        std::unique_ptr<GrammarHandle, void (*)(void*)> grammar(nullptr, release);
        NibGrammar g{};
        if (r.grammar) {
            grammar.reset(new GrammarHandle{1, r.grammar});
            g = grammar_table(r, grammar.get());
            q.grammar = &g;
        }
        q.prediction = nd::ids(r.prediction);
        Error error;
        const uint64_t id = lib_->table.submit(e_, &q, &to, nd::into(error));
        if (id == 0) return failed(error, "the engine refused the request");
        return id;
    }
    void cancel(uint64_t request) override { lib_->table.cancel(e_, request); }
    Status status() const override {
        NibStatus s{};
        s.size = sizeof s;
        Status out;
        lib_->table.status(e_, &s, {&out.slots, [](void* to, const NibSlot* from) {
                                        const NibSlot x = nd::take(from);
                                        static_cast<std::vector<Slot>*>(to)->push_back(
                                            {static_cast<SlotState>(x.state), x.request, x.prompt_tokens, x.read, x.cached,
                                             x.written, x.max_tokens, x.context_used, x.drafted, x.drafts_kept,
                                             x.first_token_s, x.prompt_ms, x.tokens_per_s, x.read_ms,
                                             x.tokens_per_round});
                                    }});
        out.failed = s.failed != 0, out.rounds = s.rounds, out.context = s.context, out.queued = s.queued;
        out.conversations = s.conversations, out.lookups = s.lookups, out.hits = s.hits;
        out.tokens_reused = s.tokens_reused, out.evictions = s.evictions;
        return out;
    }
    std::string extras() const override {
        std::string json;
        lib_->table.extras(e_, nd::into(json));
        return json.empty() ? "{}" : json;
    }
    uint64_t trim(uint64_t bytes) override { return lib_->table.trim(e_, bytes); }
    uint64_t routes(uint64_t since, size_t most, std::vector<Route>& out) const override {
        // the record's size is a fact of the model, which the engine's side has checked against its own arrays
        struct To {
            std::vector<Route>* out;
            size_t experts;
        } to{&out, experts_};
        return lib_->table.routes(e_, since, most, {&to, [](void* p, const NibRoute* from) {
                                                        const NibRoute r = nd::take(from);
                                                        const To& t = *static_cast<To*>(p);
                                                        t.out->push_back({r.seq, r.request, r.slot, r.token,
                                                                          {r.experts, r.experts + t.experts}});
                                                    }});
    }
    void set_experts(size_t n) { experts_ = n; }

private:
    LibraryPtr lib_;
    NibEngine* e_;
    size_t experts_ = 0;   // entries of a route record
};

// A start in the border's form; it points into `start` and into itself.
struct Opening {
    std::vector<NibSetting> settings;
    NibTurns turns{};
    NibHeld freed{};
    NibOpen open{};

    Opening(const Start& s, const NibHost& host) {
        if (s.options)
            for (const Options::Setting& x : s.options->settings())
                settings.push_back({sizeof(NibSetting), nd::str(x.name), nd::str(x.value)});
        open.size = sizeof open;
        open.folder = nd::str(s.folder);
        open.settings = settings.data(), open.setting_count = settings.size();
        open.front = s.front ? static_cast<const FrontProxy*>(s.front)->handle() : nullptr;
        open.host = &host;
        open.pool = s.pool, open.store = nd::str(s.store);
        open.display_may_sleep = s.display_may_sleep;
        if (s.freed) freed = nd::border(*s.freed), open.freed = &freed;
        if (!s.turns) return;
        turns = {sizeof turns, s.turns,
                 [](void* t) { static_cast<Turns*>(t)->take(); },
                 [](void* t) -> int32_t { return static_cast<Turns*>(t)->try_take(); },
                 [](void* t) { static_cast<Turns*>(t)->give(); },
                 [](void* t) { static_cast<Turns*>(t)->pass(); },
                 [](void* t) -> int32_t { return static_cast<Turns*>(t)->wanted(); }};
        open.turns = &turns;
    }
    Opening(const Opening&) = delete;
    Opening& operator=(const Opening&) = delete;
};

// The sentence for a file that the system does not load.
std::string why_not_loaded() {
#ifdef _WIN32
    const DWORD code = GetLastError();
    if (code == ERROR_BAD_EXE_FORMAT) return "it was built for another platform (or it is not a kernel file)";
    if (code == ERROR_MOD_NOT_FOUND) return "a library it needs is missing";
    return std::system_category().message(static_cast<int>(code));
#else
    const char* e = dlerror();
    const std::string_view text = e ? e : "unknown reason";
    if (text.find("wrong ELF class") != text.npos || text.find("cannot open shared object file") != text.npos ||
        text.find("invalid ELF header") != text.npos || text.find("file too short") != text.npos)
        return "it was built for another platform (or it is not a kernel file): " + std::string(text);
    return std::string(text);
#endif
}

bool complete(const NibKernel& t) {
    return t.gpu_start && t.gpu_memory && t.gpu_held && t.probe && t.front_open && t.front_close && t.front_facts &&
           t.prompt_chat && t.prompt_text && t.prompt_ids && t.prompt_view && t.prompt_close && t.encode && t.token_bytes && t.token_special &&
           t.parser_open && t.parser_close && t.parser_push && t.parser_finish && t.plan && t.engine_open &&
           t.engine_close && t.prepare && t.submit && t.cancel && t.status && t.extras && t.trim && t.routes;
}

}  // namespace

Result<std::unique_ptr<KernelFile>> KernelFile::load(const std::filesystem::path& file, Host& host) {
    auto lib = std::make_shared<Library>();
    std::error_code ec;
    const std::filesystem::path path = std::filesystem::absolute(file, ec);
#ifdef _WIN32
    const auto shown = [&] {
        const std::u8string u = path.u8string();
        return std::string(u.begin(), u.end());
    }();
    lib->handle = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
#else
    const std::string shown = path.string();
    lib->handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    if (!lib->handle) return fail("{} cannot be loaded: {}", shown, why_not_loaded());
#ifdef _WIN32
    const auto entry = reinterpret_cast<NibEntry>(
        reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib->handle), NIB_ENTRY_NAME)));
#else
    const auto entry = reinterpret_cast<NibEntry>(dlsym(lib->handle, NIB_ENTRY_NAME));
#endif
    if (!entry) return fail("{} is not a kernel: it has no function {}", shown, NIB_ENTRY_NAME);
    const NibKernel* table = entry();
    // The size and the version stand at the front of every version's table: they are read before anything else.
    if (!table || table->size < offsetof(NibKernel, name)) return fail("{} has no kernel table", shown);
    if (table->api != NIB_API)
        return fail("{} was built for version {} of the kernel interface, this server has version {}: a kernel built for "
                    "this server is needed",
                    shown, table->api, NIB_API);
    lib->table = nd::take(table);
    if (!complete(lib->table)) return fail("{} is incomplete: functions are missing from its table", shown);
    const NibOption* o = lib->table.options;
    for (size_t i = 0; i < lib->table.option_count; ++i, o = nd::next(o)) {
        const NibOption x = nd::take(o);
        lib->options.push_back({nd::view(x.name), nd::view(x.key), nd::view(x.help), static_cast<OptionKind>(x.kind),
                                nd::view(x.def), nd::view(x.choices), x.changes_output != 0, nd::view(x.title),
                                nd::view(x.section)});
    }
    lib->host = &host;
    lib->host_table = {sizeof(NibHost), &host, nd::str(host.version()), [](void* user, int32_t level, NibStr line) {
                           static_cast<Host*>(user)->log(static_cast<Host::Level>(level), nd::view(line));
                       }};
    std::unique_ptr<KernelFile> k(new KernelFile());
    k->library_ = std::move(lib);
    return k;
}

KernelFile::~KernelFile() = default;

std::string_view KernelFile::name() const { return nd::view(library_->table.name); }
std::string_view KernelFile::version() const { return nd::view(library_->table.version); }
std::string_view KernelFile::commit() const { return nd::view(library_->table.commit); }
std::string_view KernelFile::gpu() const { return nd::view(library_->table.gpu); }
std::span<const Option> KernelFile::options() const { return library_->options; }

Result<> KernelFile::start_gpu() const {
    Error why;
    if (!library_->table.gpu_start(&library_->host_table, nd::into(why))) return failed(why, "the GPU cannot be started");
    return {};
}

std::optional<Memory> KernelFile::memory() const {
    NibMemory m{};
    m.size = sizeof m;
    if (!library_->table.gpu_memory(&m)) return std::nullopt;
    return nd::memory(m);
}

std::optional<Gpu::Held> KernelFile::held() const {
    NibHeld h{};
    h.size = sizeof h;
    if (!library_->table.gpu_held(&h)) return std::nullopt;
    return Gpu::Held{nd::held(h), h.process != 0};
}

Result<Model> KernelFile::probe(std::string_view folder) const {
    NibModel m{};
    m.size = sizeof m;
    Error why;
    if (!library_->table.probe(nd::str(folder), &m, nd::into(why))) return failed(why, "the folder holds another model");
    return Model{nd::view(m.id), m.max_context};
}

Result<std::unique_ptr<Front>> KernelFile::front(const Start& start) const {
    const Opening o(start, library_->host_table);
    Error error;
    NibFront* f = library_->table.front_open(&o.open, nd::into(error));
    if (!f) return failed(error, "the kernel could not read the model folder");
    return std::make_unique<FrontProxy>(library_, f);
}

Result<Need> KernelFile::plan(const Start& start) const {
    const Opening o(start, library_->host_table);
    NibNeed n{};
    n.size = sizeof n;
    std::string detail;
    Error error;
    if (!library_->table.plan(&o.open, &n, nd::into(detail), nd::into(error))) return failed(error, "the kernel has no plan");
    return Need{n.device_fixed, n.pool_min, n.pool_want, n.pool_per_token, n.pinned, n.context, n.slots, n.load_seconds,
                nd::abilities(n.abilities), std::move(detail)};
}

Result<std::unique_ptr<Engine>> KernelFile::open(const Start& start) const {
    const Opening o(start, library_->host_table);
    Error error;
    NibEngine* e = library_->table.engine_open(&o.open, nd::into(error));
    if (!e) return failed(error, "the kernel could not load the model");
    auto engine = std::make_unique<EngineProxy>(library_, e);
    if (start.front) {
        const Facts& f = start.front->facts();
        engine->set_experts(static_cast<size_t>(f.route_layers) * static_cast<size_t>(f.route_top_k));
    }
    return engine;
}

std::vector<std::filesystem::path> kernel_files(const std::filesystem::path& folder) {
#ifdef _WIN32
    constexpr const char* kFile = "kernel.dll";
#else
    constexpr const char* kFile = "kernel.so";
#endif
    std::vector<std::filesystem::path> out;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
        if (std::filesystem::exists(it->path() / kFile, ec)) out.push_back(it->path() / kFile);
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace nibbler::models
