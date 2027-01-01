// table.cpp - loading and unloading models, and who is let in when (table.h). One thread of its own does the loading, so a
// client that goes away never leaves a model half loaded.
#include "server/models/table.h"

#include <algorithm>
#include <chrono>

#include "server/base/base.h"

namespace nibbler::models {

using namespace std::chrono_literals;

namespace {

// After a failed load, requests are refused with its reason for this long; only an explicit load tries again at once.
// Otherwise every request of a client that repeats itself would unload the working model for nothing.
constexpr double kRetryAfterS = 30;

std::string gib(uint64_t bytes) { return std::format("{:.1f} GiB", static_cast<double>(bytes) / (1ull << 30)); }

// A folder name made from a model's id. Different ids get different names, also where a file system takes 'A' for 'a':
// an id with anything but small letters, digits, '-', '_' and '.' gets a hash behind it.
std::string folder_name(std::string_view id) {
    std::string s(id);
    bool as_it_is = !id.starts_with('.') && !id.ends_with('.');
    uint32_t hash = 2166136261u;   // FNV-1a
    for (char& c : s) {
        hash = (hash ^ static_cast<unsigned char>(c)) * 16777619u;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') continue;
        as_it_is = false;
        if (!(c >= 'A' && c <= 'Z')) c = '_';
    }
    return as_it_is ? s : std::format("{}-{:08x}", s.starts_with('.') ? "_" + s : s, hash);
}

}  // namespace

class Table::Model {
public:
    ModelSettings settings;
    std::string id;
    std::string store;

    std::mutex know_mu;                          // one know() at a time; never taken while the table's lock is held
    // Below: guarded by the table's lock.
    std::shared_ptr<const KernelFile> kernel;    // null: none is known
    Options options;
    std::shared_ptr<const Front> front;          // null: not open. Later than its kernel, so it goes first
    Need plan;
    ModelState state = ModelState::unloaded;
    std::string error;
    double state_since = 0, load_seconds = 0;
    double failed_at = 0;                        // the last load, if it failed
    std::unique_ptr<Turns> turns;                // the engine's; outlives it
    std::unique_ptr<Engine> engine;              // null while it loads
    Need need;                                   // of the engine's start
    int32_t leases = 0;
    mutable int32_t peeks = 0;
    bool leaving = false;                        // the engine is about to be closed: no more peeks
    double used_at = 0;                          // when it was loaded or the last request came or went, mono_ms()

    bool loaded() const { return engine != nullptr; }
};

Table::Table(Config config, std::vector<std::shared_ptr<const KernelFile>> kernels, Host& host)
    : config_(std::move(config)), kernels_(std::move(kernels)), host_(host) {
    for (const ModelSettings& s : config_.models) {
        auto m = std::make_unique<Model>();
        m->settings = s;
        m->id = s.id;
        m->state_since = unix_now();
        if (const auto r = know(*m); !r) m->error = r.error().message;
        if (m->id.empty()) m->id = std::filesystem::path(std::u8string(s.folder.begin(), s.folder.end())).filename().string();
        if (!m->error.empty()) host_.log(Host::Level::error, std::format("the model '{}' cannot be loaded: {}", m->id, m->error));
        // Models without names of their own must not take each other's, nor one that the settings give to another.
        const auto taken = [&](std::string_view id) {
            return find(id) || std::ranges::any_of(config_.models, [&](const ModelSettings& o) { return &o != &s && o.id == id; });
        };
        const std::string base = m->id;
        for (int n = 2; taken(m->id); ++n) m->id = std::format("{}-{}", base, n);
        if (!config_.store.empty()) m->store = config_.store + "/" + folder_name(m->id);
        models_.push_back(std::move(m));
    }
    thread_ = std::thread([this] { work(); });
}

Table::~Table() { close(); }

Table::Model* Table::find(std::string_view id) const {
    for (const auto& m : models_)
        if (m->id == id) return m.get();
    return nullptr;
}

Table::Model& Table::default_model() const {
    Model* m = find(config_.default_model);
    return m ? *m : *models_.front();
}

ModelStatus Table::describe(const Model& m) const {
    ModelStatus s;
    s.id = m.id, s.folder = m.settings.folder, s.options = m.settings.options;
    if (m.kernel) s.kernel = m.kernel->name(), s.kernel_version = m.kernel->version(), s.kernel_commit = m.kernel->commit();
    s.state = m.state;
    s.error = m.error;
    s.is_default = &m == &default_model();
    s.need = m.engine ? m.need : m.plan;
    s.context = s.need.context;
    s.state_since = m.state_since, s.load_seconds = m.load_seconds;
    s.running = m.leases;
    for (const auto& t : tickets_) s.waiting += t->model == &m && t->kind == Ticket::Kind::request;
    return s;
}

std::vector<ModelStatus> Table::list() const {
    std::lock_guard lock(mu_);
    std::vector<ModelStatus> out;
    for (const auto& m : models_) out.push_back(describe(*m));
    return out;
}

ModelStatus Table::status(const Model& m) const {
    std::lock_guard lock(mu_);
    return describe(m);
}

Table::Model* Table::loaded() const {
    std::lock_guard lock(mu_);
    Model* last = nullptr;
    for (const auto& m : models_)
        if (m->loaded() && (!last || m->used_at > last->used_at)) last = m.get();
    return last;
}

Result<std::shared_ptr<const Front>> Table::front(Model& m) {
    {
        std::lock_guard lock(mu_);
        if (m.front) return m.front;
    }
    if (auto r = know(m); !r) return fail(Fault::busy, "the model {} cannot be used: {}", m.id, r.error().message);
    std::lock_guard lock(mu_);
    return m.front;
}

bool Table::peek(const Model& m, const std::function<void(Engine&, const Need&)>& use) const {
    {
        std::lock_guard lock(mu_);
        if (!m.loaded() || m.leaving) return false;
        ++m.peeks;
    }
    use(*m.engine, m.need);
    std::lock_guard lock(mu_);
    --m.peeks;
    changed_.notify_all();
    return true;
}

Holding Table::held() const {
    Holding h{.ram = process_ram()};
    std::vector<std::string_view> whole;   // makers whose part is already counted for all kernel files
    for (const auto& k : kernels_) {
        const auto one = k->gpu().empty() || std::ranges::contains(whole, k->gpu()) ? std::nullopt : k->held();
        if (!one) continue;
        HeldMemory& sum = h.gpus[std::string(k->gpu())];
        if (one->process) sum = {}, whole.push_back(k->gpu());
        sum.gpu += one->memory.gpu, sum.mapped += one->memory.mapped;
    }
    // Some drivers show what a GPU uses among the process's own memory, too: it counts once.
    for (const auto& [maker, m] : h.gpus)
        for (const uint64_t shown : {m.mapped, m.gpu})
            if (h.ram >= shown) h.ram -= shown;
    return h;
}

// ---- finding out about a model ------------------------------------------------------------------------------------

Result<> Table::know(Model& m) {
    std::lock_guard one(m.know_mu);
    std::shared_ptr<const KernelFile> kernel;
    {
        std::lock_guard lock(mu_);
        if (m.front) return {};
        kernel = m.kernel;
    }
    std::string id;
    if (!kernel) {
        std::string why;
        for (const auto& k : kernels_) {
            if (!m.settings.kernel.empty() && k->name() != m.settings.kernel) continue;
            const auto found = k->probe(m.settings.folder);
            if (found) {
                kernel = k, id = found->id;
                break;
            }
            why += std::format("{}{}: {}", why.empty() ? "" : "; ", k->name(), found.error().message);
        }
        if (!kernel && why.empty())
            return m.settings.kernel.empty() ? fail("there is no kernel") : fail("there is no kernel '{}'", m.settings.kernel);
        if (!kernel) return fail("no kernel can load {} ({})", m.settings.folder, why);
    }
    Options options(kernel->options());
    for (const auto& [name, value] : m.settings.options) {
        std::string_view known = name;
        for (const Option& o : kernel->options())
            if (o.key == name) known = o.name;
        NIBBLER_TRY(options.set(known, value));
    }
    HeldMemory freed{.ram = config_.freed.ram};
    if (const auto it = config_.freed.gpus.find(kernel->gpu()); it != config_.freed.gpus.end())
        freed.gpu = it->second.gpu, freed.mapped = it->second.mapped;
    const Start start{.folder = m.settings.folder, .options = &options, .host = &host_, .freed = &freed};
    auto front = kernel->front(start);
    if (!front) return std::unexpected(front.error());
    // What a start would give, for the lists. That it cannot start now is no reason to hide the model.
    const auto plan = kernel->plan(start);
    std::lock_guard lock(mu_);
    if (m.id.empty()) m.id = id;
    m.kernel = std::move(kernel);
    m.options = std::move(options);
    m.front = std::move(*front);
    if (plan) m.plan = *plan;
    else m.error = plan.error().message;
    return {};
}

// ---- the thread that loads -----------------------------------------------------------------------------------------

void Table::set_state(Model& m, ModelState s) {
    m.state = s;
    m.state_since = unix_now();
}

// Free memory is no matter here: a loaded model still has it. A plan that fails for lack of it says `busy`.
Result<> Table::check(Model& m) {
    NIBBLER_TRY(know(m));
    NIBBLER_TRY(m.kernel->start_gpu());
    const auto need = m.kernel->plan({.folder = m.settings.folder, .options = &m.options, .front = m.front.get(), .host = &host_,
                                      .store = m.store});
    if (!need && need.error().fault != Fault::busy) return std::unexpected(need.error());
    return {};
}

// Beside the loaded ones means: all of them take turns, none is of the same kernel (whose file may keep something for
// its one engine), and the memory they leave is enough, without the slower memory
// the GPU gets once its own is used up. A model whose conversations would get less than half the room they have when it
// is alone is better loaded alone. The error is of a start that is impossible whatever is loaded.
Result<bool> Table::fits_beside(Model& m) {
    if (!config_.side_by_side) return false;
    Need alone;
    {
        std::lock_guard lock(mu_);
        for (const auto& o : models_)
            if (o->loaded() && (!o->need.abilities.turns || o->kernel == m.kernel)) return false;
        alone = m.plan;
    }
    const auto need = m.kernel->plan({.folder = m.settings.folder, .options = &m.options, .front = m.front.get(), .host = &host_,
                                      .store = m.store});
    if (!need) return need.error().fault == Fault::busy ? Result<bool>(false) : std::unexpected(need.error());
    if (!need->abilities.turns || need->pool_want < alone.pool_want / 2) return false;
    const auto room = m.kernel->memory();
    if (!room) return true;
    const uint64_t gpu = need->device_fixed + need->pool_want, ram = need->pinned + config_.free_ram;
    const auto lacks = [&](uint64_t bytes, uint64_t free, std::string_view of) {
        if (bytes <= free) return false;
        host_.log(Host::Level::info, std::format("{} does not fit beside the loaded models: {} {} and {} are free", m.id,
                                                 gib(bytes), of, gib(free)));
        return true;
    };
    if (room->one) return !lacks(gpu + ram, room->ram, "of memory are needed");
    return !lacks(gpu, room->gpu, "of the GPU's memory are needed") &&
           !lacks(ram, room->ram, "of RAM are needed, with what must stay free,") &&
           !lacks(need->pinned, room->mapped, "of RAM for the GPU are needed") &&
           !lacks(gpu + need->pinned, room->commit, "of RAM and page file are needed, for the GPU's memory too,");
}

Result<> Table::start(Model& m) {
    NIBBLER_TRY(know(m));
    // Nobody changes these once know() has succeeded.
    Start start{.folder = m.settings.folder, .options = &m.options, .front = m.front.get(), .host = &host_, .store = m.store,
                .display_may_sleep = config_.display_may_sleep};
    NIBBLER_TRY(m.kernel->start_gpu());
    auto need = m.kernel->plan(start);
    if (!need) return std::unexpected(need.error());
    if (const uint64_t least = need->device_fixed + need->pool_min, free = m.kernel->memory().value_or(Memory{}).most;
        free > 0 && least > free)
        return fail(Fault::busy, "it needs {} of GPU memory and {} are free: close other programs that use the GPU, or choose "
                    "options that need less", gib(least), gib(free));
    host_.log(Host::Level::info, std::format("loading {} with the kernel {} {}", m.id, m.kernel->name(), m.kernel->version()));
    auto turns = gate_.lane();
    // Null says that no other engine will be open: some then keep the GPU awake between their requests.
    if (config_.side_by_side && need->abilities.turns) start.turns = turns.get();
    auto engine = [&] {
        Turn turn(turns.get());
        return m.kernel->open(start);
    }();
    if (!engine) return std::unexpected(engine.error());
    std::lock_guard lock(mu_);
    m.turns = std::move(turns);
    m.engine = std::move(*engine);
    m.need = std::move(*need);
    m.used_at = mono_ms();
    return {};
}

void Table::stop(std::unique_lock<std::mutex>& lock, Model& m) {
    m.leaving = true;
    changed_.wait(lock, [&] { return m.peeks == 0; });
    std::unique_ptr<Engine> engine = std::move(m.engine);
    std::unique_ptr<Turns> turns = std::move(m.turns);
    lock.unlock();
    host_.log(Host::Level::info, std::format("unloading {}", m.id));
    {
        Turn turn(turns.get());
        engine.reset();
    }
    lock.lock();
    m.leaving = false;
    ++changes_;
    set_state(m, ModelState::unloaded);
    changed_.notify_all();
}

void Table::let_in(Model& m) {
    for (auto it = tickets_.begin(); it != tickets_.end();) {
        Ticket& t = **it;
        if (t.model != &m || t.kind == Ticket::Kind::unload) {
            ++it;
            continue;
        }
        if (t.kind == Ticket::Kind::request) ++m.leases;
        t.done = true;
        it = tickets_.erase(it);
    }
    changed_.notify_all();
}

void Table::turn_away(Model& m, const Error& error) {
    for (auto it = tickets_.begin(); it != tickets_.end();) {
        Ticket& t = **it;
        if (t.model != &m || t.kind == Ticket::Kind::unload) {
            ++it;
            continue;
        }
        t.error = error;
        t.done = true;
        it = tickets_.erase(it);
    }
    changed_.notify_all();
}

void Table::failed(Model& m, const std::string& why) {
    host_.log(Host::Level::error, std::format("{} could not be loaded: {}", m.id, why));
    m.error = why;
    m.failed_at = unix_now();
    set_state(m, ModelState::unloaded);
    // Whatever went wrong, the request itself was right: it can be sent again.
    turn_away(m, {std::format("{} could not be loaded: {}", m.id, why), Fault::busy});
}

void Table::finish(const std::shared_ptr<Ticket>& t) {
    t->done = true;
    std::erase(tickets_, t);
    changed_.notify_all();
}

// Those that must be kept are never asked; idle ones go before busy ones, then the one that was used longest ago.
Table::Model* Table::makes_room(const Model& for_whom) const {
    Model* best = nullptr;
    for (const auto& m : models_) {
        if (!m->loaded() || m.get() == &for_whom || m->settings.keep) continue;
        if (!best || std::pair(m->leases > 0, m->used_at) < std::pair(best->leases > 0, best->used_at)) best = m.get();
    }
    return best;
}

bool Table::serve(std::unique_lock<std::mutex>& lock, const std::shared_ptr<Ticket>& t) {
    Model& m = *t->model;
    if (t->kind == Ticket::Kind::unload) {
        if (m.loaded() && m.leases > 0) return leaves_ = &m, false;
        if (m.loaded()) stop(lock, m);
        finish(t);
        return true;
    }
    if (m.loaded()) return let_in(m), true;
    if (!t->may_load) {
        t->error = not_loaded(m);
        finish(t);
        return true;
    }
    // Whatever is unlocked for below, only this thread loads and unloads; but the queue may have changed after it.
    if (std::ranges::any_of(models_, [](const auto& o) { return o->loaded(); }) && t->no_room != changes_) {
        lock.unlock();
        auto r = t->checked ? Result<>() : check(m);
        const auto fits = r ? fits_beside(m) : Result<bool>(false);
        if (!fits) r = std::unexpected(fits.error());
        lock.lock();
        t->checked = true;
        if (!r) return failed(m, r.error().message), true;
        if (!*fits) return t->no_room = changes_, true;
        if (t->done || tickets_.empty() || tickets_.front() != t) return true;
    } else if (t->no_room == changes_) {
        Model* const other = makes_room(m);
        if (!other) {
            failed(m, "the models that are loaded stay loaded (keepLoaded) and leave no room for it");
            return true;
        }
        if (other->leases > 0) return leaves_ = other, false;
        stop(lock, *other);
        // Without side_by_side nothing else is loaded now; with it the next look says whether that was enough.
        return true;
    }
    m.error.clear();
    m.failed_at = 0;
    set_state(m, ModelState::loading);
    changed_.notify_all();
    lock.unlock();
    const double t0 = mono_ms();
    const auto r = start(m);
    const double seconds = (mono_ms() - t0) / 1000;
    if (r) host_.log(Host::Level::info, std::format("{} is loaded after {:.1f} s (context {}, {} at once)", m.id, seconds,
                                                    m.need.context, m.need.slots));
    lock.lock();
    ++changes_;
    if (r) {
        m.load_seconds = seconds;
        set_state(m, ModelState::loaded);
        let_in(m);
    } else {
        failed(m, r.error().message);
    }
    return true;
}

bool Table::step(std::unique_lock<std::mutex>& lock) {
    leaves_ = nullptr;
    if (quit_) {
        for (const auto& m : models_)
            if (m->loaded() && m->leases == 0) return stop(lock, *m), true;
        return false;
    }
    if (!tickets_.empty() && serve(lock, tickets_.front())) return true;
    for (const auto& m : models_) {
        if (!m->loaded() || m->leases > 0 || m->settings.unload_after_s <= 0) continue;
        if (mono_ms() - m->used_at >= 1000.0 * m->settings.unload_after_s) return stop(lock, *m), true;
    }
    return false;
}

std::optional<double> Table::idle_until() const {
    std::optional<double> first;
    for (const auto& m : models_) {
        if (!m->loaded() || m->leases > 0 || m->settings.unload_after_s <= 0) continue;
        const double then = m->used_at + 1000.0 * m->settings.unload_after_s;
        if (!first || then < *first) first = then;
    }
    return first;
}

void Table::work() {
    std::unique_lock lock(mu_);
    for (;;) {
        if (step(lock)) continue;
        if (quit_ && std::ranges::none_of(models_, [](const auto& m) { return m->loaded(); })) return;
        if (const auto then = idle_until()) wake_.wait_for(lock, std::chrono::duration<double, std::milli>(*then - mono_ms() + 1));
        else wake_.wait(lock);
    }
}

// ---- those who wait ------------------------------------------------------------------------------------------------

std::shared_ptr<Table::Ticket> Table::queue(Ticket::Kind kind, Model& m, bool may_load) {
    tickets_.push_back(std::make_shared<Ticket>(Ticket{.kind = kind, .model = &m, .may_load = may_load}));
    wake_.notify_all();
    return tickets_.back();
}

Error Table::not_loaded(const Model& m) const {
    std::string others;
    int count = 0;
    for (const auto& o : models_)
        if (o->loaded()) others += (count++ ? ", " : "") + o->id;
    return {std::format("the model {} is not loaded{}: load it with POST /models/load", m.id,
                        count ? std::format(" ({} {})", others, count == 1 ? "is" : "are") : "")};
}

Table::Lease::~Lease() {
    if (!table_) return;
    std::lock_guard lock(table_->mu_);
    model_->used_at = mono_ms();
    if (--model_->leases == 0) table_->wake_.notify_all();
}

Engine& Table::Lease::engine() const { return *model_->engine; }
const Need& Table::Lease::need() const { return model_->need; }

// While it is being unloaded it is not there any more, and while another model waits for its place, nobody overtakes.
bool Table::open_to_requests(const Model& m) const {
    return m.loaded() && !m.leaving && leaves_ != &m && (config_.side_by_side || tickets_.empty());
}

Result<Table::Lease> Table::acquire(Model& m, std::optional<bool> load, const std::function<bool()>& waiting) {
    std::unique_lock lock(mu_);
    if (quit_) return fail(Fault::busy, "the server is stopping");
    m.used_at = mono_ms();
    if (open_to_requests(m)) {
        ++m.leases;
        return Lease(this, &m);
    }
    const bool may_load = load.value_or(config_.switch_on_request);
    if (!m.loaded() && m.state != ModelState::loading) {
        if (!may_load) return std::unexpected(not_loaded(m));
        if (m.failed_at > 0 && unix_now() - m.failed_at < kRetryAfterS)
            return fail(Fault::busy, "{} could not be loaded: {}", m.id, m.error);
    }
    const auto t = queue(Ticket::Kind::request, m, may_load);
    while (!changed_.wait_for(lock, 100ms, [&] { return t->done; })) {
        lock.unlock();
        const bool go_on = waiting();
        lock.lock();
        if (!go_on && !t->done) {
            std::erase(tickets_, t);
            wake_.notify_all();   // another one may be at the head now
            return fail("the client has gone");
        }
    }
    if (t->error) return std::unexpected(*t->error);
    return Lease(this, &m);
}

Result<> Table::load(Model& m, bool wait) {
    std::unique_lock lock(mu_);
    if (quit_) return fail(Fault::busy, "the server is stopping");
    if (open_to_requests(m)) return {};
    const auto t = queue(Ticket::Kind::load, m);
    if (!wait) return {};
    changed_.wait(lock, [&] { return t->done; });
    if (t->error) return std::unexpected(*t->error);
    return {};
}

Result<> Table::unload(Model& m, bool wait) {
    std::unique_lock lock(mu_);
    if (quit_) return fail(Fault::busy, "the server is stopping");
    if (!wait && m.leases > 0)
        return fail(Fault::busy, "{} is answering {} request{}: wait for {}, or unload it with ?wait=1", m.id, m.leases,
                    m.leases == 1 ? "" : "s", m.leases == 1 ? "it" : "them");
    turn_away(m, {std::format("{} was unloaded while this request waited for it", m.id), Fault::busy});
    wake_.notify_all();
    if (!m.loaded() && m.state != ModelState::loading) return {};
    const auto t = queue(Ticket::Kind::unload, m);
    if (wait) changed_.wait(lock, [&] { return t->done; });
    return {};
}

void Table::end_waiting() {
    {
        std::lock_guard lock(mu_);
        quit_ = true;
        for (const auto& t : tickets_) {
            if (t->kind != Ticket::Kind::unload) t->error = Error{"the server is stopping", Fault::busy};
            t->done = true;
        }
        tickets_.clear();
    }
    changed_.notify_all();
    wake_.notify_all();
}

void Table::close() {
    end_waiting();
    if (thread_.joinable()) thread_.join();
}

}  // namespace nibbler::models
