// engine.cpp - the full fake model's rounds (engine.h). In a round every request reads a part of its prompt or writes a
// few tokens, so nobody's reading holds up anybody's writing.
#include "engine.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <tuple>
#include <utility>

#include "script.h"
#include "sdk/json/builder.h"
#include "sdk/json/json.h"

namespace fake_full {

using namespace nibbler;

namespace {

constexpr int32_t kReadPerRound = 64;
constexpr size_t kDrafts = 2;                       // a round writes one token more than drafts are kept
constexpr std::chrono::milliseconds kRoundLimit{300};   // a round that takes longer will never end
constexpr size_t kRoutesKept = 1024, kNewestRoutes = 8;
constexpr int32_t kMostAlternatives = 20;
constexpr std::string_view kStoreFile = "fake-full.json";

double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string_view name_of(const Request& r) {
    if (!r.grammar) return "none";
    if (r.grammar_start == GrammarStart::trigger) return "trigger";
    return r.grammar_start == GrammarStart::reply ? "reply" : "after_thinking";
}

// What the engine was asked for, for !request: every field that does not come from the front.
std::string request_json(const Request& r) {
    std::string s;
    json::Builder b(s);
    const auto real = [&](std::string_view name, float v) { b.member(name, std::round(v * 1e6) / 1e6); };
    b.begin_object().member("max_tokens", r.max_tokens).member("more", static_cast<uint64_t>(r.more.size()));
    real("temperature", r.sampling.temperature), real("top_p", r.sampling.top_p), real("min_p", r.sampling.min_p);
    b.member("top_k", r.sampling.top_k);
    real("presence", r.sampling.presence), real("frequency", r.sampling.frequency);
    real("repetition", r.sampling.repetition);
    b.member("last_n", r.sampling.last_n).member("seed", r.sampling.seed).key("stop_ids").begin_array();
    for (const int32_t t : r.stop_ids) b.integer(t);
    b.end_array().member("top_logprobs", r.top_logprobs).member("think_budget", r.think_budget);
    b.member("think_loop", r.think_loop).member("cache_salt", r.cache_salt).member("cache", r.cache);
    b.member("one_call", r.one_call).member("watched", r.watched).member("grammar", name_of(r));
    b.member("grammar_trigger", r.grammar_trigger).end_object();
    return s;
}

}  // namespace

// ---- the start and the end ------------------------------------------------------------------------------------------

FullEngine::FullEngine(const FullFront& front, const Settings& settings, uint64_t pool, std::string_view store, Turns* turns)
    : front_(front), settings_(settings), turns_(turns), store_(store), slots_(static_cast<size_t>(settings.slots)), conversations_(pool),
      bits_((static_cast<size_t>(front.facts().vocab) + 31) / 32) {
    if (!store_.empty()) {
        std::ifstream in(path_of(store_) / kStoreFile, std::ios::binary);
        const std::string text(std::istreambuf_iterator<char>(in), {});
        json::Document doc;
        if (doc.parse(text)) {
            starts_ = doc.root()["starts"].as_int64();
            conversations_before_ = doc.root()["conversations"].as_int64();
        }
    }
    ++starts_;
    thread_ = std::thread([this] { run(); });
}

FullEngine::~FullEngine() {
    {
        std::lock_guard lock(mu_);
        quit_ = true;
    }
    wake_.notify_all();
    thread_.join();
    if (store_.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(path_of(store_), ec);
    std::ofstream(path_of(store_) / kStoreFile, std::ios::binary)
        << std::format("{{\"starts\": {}, \"conversations\": {}}}\n", starts_, conversations_.size());
}

// ---- the calls from other threads ----------------------------------------------------------------------------------

Result<> FullEngine::prepare(Prompt& prompt, bool cache) {
    for (Seen& s : static_cast<FullPrompt&>(prompt).media) {
        if (cache) {
            std::lock_guard lock(pictures_mu_);
            if (const auto known = pictures_.find(s.media->content); known != pictures_.end()) {
                s.colours = known->second;
                continue;
            }
        }
        auto colours = look_at(*s.media);   // without the lock: decoding takes time
        if (!colours) return std::unexpected(colours.error());
        s.colours = std::move(*colours);
        std::lock_guard lock(pictures_mu_);
        ++pictures_read_;
        if (cache && pictures_.size() < 256) pictures_[s.media->content] = s.colours;
    }
    return {};
}

Result<> FullEngine::check(const Request& r, const FullPrompt& p) const {
    const Abilities& can = settings_.abilities;
    const size_t read = p.tokens.size() + r.more.size();
    if (read >= static_cast<size_t>(settings_.context))
        return fail("the prompt has {} tokens, the context holds {}", read, settings_.context);
    if (r.max_tokens < 1) return fail("max_tokens is {}: at least one token must be written", r.max_tokens);
    for (const auto ids : {r.more, r.stop_ids})
        for (const int32_t t : ids)
            if (t < 0 || t >= front_.facts().vocab) return fail("token {} is outside the vocabulary", t);
    if (r.top_logprobs > kMostAlternatives)
        return fail("at most {} alternatives for a token are possible", kMostAlternatives);
    // The server knows from the plan what is missing here, so a request for it is the server's mistake.
    for (const auto& [asked, able, what] :
         {std::tuple{r.think_budget > 0 || r.think_loop > 0, can.ends_thinking, "a limit for the thinking"},
          {r.grammar != nullptr, can.grammar, "a grammar"},
          {r.top_logprobs >= 0, can.logprobs, "probabilities"},
          {r.one_call, can.one_call, "a stop after one call"}})
        if (asked && !able) return fail(Fault::broken, "the request wants {}, which this start does not have", what);
    for (const Seen& s : p.media)
        if (s.colours.empty()) return fail(Fault::broken, "the pictures of the prompt were not prepared");
    return {};
}

Result<uint64_t> FullEngine::submit(const Request& r, Sink* sink) {
    const auto& prompt = static_cast<const FullPrompt&>(*r.prompt);   // it comes back as the class the front made
    NIBBLER_TRY(check(r, prompt));
    auto job = std::make_unique<Job>();
    job->sink = sink, job->submitted = Clock::now();
    job->stop_ids.assign(r.stop_ids.begin(), r.stop_ids.end());
    job->prediction = prompt.prediction;
    if (job->prediction.empty()) job->prediction.assign(r.prediction.begin(), r.prediction.end());
    job->salt = r.cache_salt, job->cache = r.cache, job->one_call = r.one_call;
    job->max_tokens = r.max_tokens, job->top_logprobs = r.top_logprobs;
    job->think_budget = r.think_budget, job->think_loop = r.think_loop;
    job->grammar = r.grammar, job->grammar_start = r.grammar_start, job->grammar_trigger = r.grammar_trigger;
    job->thinking = prompt.thinking, job->may_think = prompt.may_think, job->in_call = prompt.opened;
    job->after_thinking.assign(prompt.after_thinking.begin(), prompt.after_thinking.end());
    job->script = prompt.script;
    fill_in(front_, job->script, Step::Kind::tell_pictures, describe(prompt.media));
    fill_in(front_, job->script, Step::Kind::tell_request, request_json(r));
    // Two pictures have the same tokens: for the cache their content takes the tokens' places.
    job->keys = prompt.tokens;
    for (const Seen& s : prompt.media)
        for (size_t i = 0; i < s.tokens; ++i)
            job->keys[s.at + i] = -1 - static_cast<int32_t>((s.media->content * 0x9E3779B97F4A7C15ull + i) >> 33);
    job->keys.insert(job->keys.end(), r.more.begin(), r.more.end());
    job->prompt_tokens = static_cast<int32_t>(job->keys.size());
    follow(*job, r.more);
    // Without the ability the server writes this, in a second request.
    if (!settings_.abilities.ends_thinking) job->after_thinking.clear();
    uint64_t id;
    {
        std::lock_guard lock(mu_);
        if (failed_)
            return fail(Fault::broken, "the engine has stopped after a round that did not end: load the model again");
        id = job->id = ++last_id_;
        queue_.push_back(std::move(job));
    }
    wake_.notify_all();
    return id;
}

// `more` is what the reply has already: finds the place in the script where the model goes on.
void FullEngine::follow(Job& job, std::span<const int32_t> more) const {
    for (size_t i = 0; i < more.size(); ++i) {
        const int32_t id = more[i];
        size_t next = job.at;
        while (next < job.script.size() && job.script[next].kind != Step::Kind::token) ++next;
        const bool own = next < job.script.size() && job.script[next].value == id;
        for (; own && job.at <= next; ++job.at)
            if (job.script[job.at].kind == Step::Kind::slow) job.slow_ms = job.script[job.at].value;
        if (job.thinking && id == kEndThink) {
            job.thinking = false;
            if (!own) skip_past(job, kEndThink);
            const size_t n = std::min(job.after_thinking.size(), more.size() - i - 1);
            if (n > 0 && std::ranges::equal(more.subspan(i + 1, n), job.after_thinking)) i += n, job.in_call = true;
        } else if (job.may_think && !job.thinking && id == kThink) {
            job.thinking = true;
        } else if (!job.thinking && (id == kCall || id == kEndCall)) {
            job.in_call = id == kCall;
        }
    }
}

void FullEngine::cancel(uint64_t request) {
    std::lock_guard lock(mu_);
    for (const auto& j : slots_)
        if (j && j->id == request) j->cancelled = true;
    for (const auto& j : queue_)
        if (j->id == request) j->cancelled = true;
    wake_.notify_all();
}

Status FullEngine::status() const {
    std::lock_guard lock(mu_);
    const auto now = Clock::now();
    Status s;
    s.failed = failed_, s.rounds = rounds_, s.context = settings_.context, s.queued = static_cast<int32_t>(queue_.size());
    for (const auto& j : slots_) {
        Slot& slot = s.slots.emplace_back();
        if (!j) continue;
        slot.state = j->reading() ? SlotState::reading : SlotState::writing;
        slot.request = j->id, slot.prompt_tokens = j->prompt_tokens, slot.read = j->read, slot.cached = j->cached;
        slot.written = j->written, slot.max_tokens = j->max_tokens, slot.context_used = j->read + j->written;
        slot.drafted = j->drafted, slot.drafts_kept = j->drafts_kept;
        slot.first_token_s = j->first_token_s, slot.prompt_ms = j->prompt_ms;
        if (j->reading()) slot.read_ms = ms_between(j->started, now);
        if (j->written == 0) continue;
        slot.tokens_per_s = static_cast<float>(j->written * 1000.0 / std::max(0.001, ms_between(j->read_end, j->latest)));
        slot.tokens_per_round = static_cast<float>(j->written) / static_cast<float>(j->rounds);
    }
    s.conversations = static_cast<int32_t>(conversations_.size());
    s.lookups = conversations_.lookups, s.hits = conversations_.hits;
    s.tokens_reused = conversations_.tokens_reused, s.evictions = conversations_.evictions;
    return s;
}

std::string FullEngine::extras() const {
    std::string s;
    json::Builder b(s);
    b.begin_object().member("starts", starts_).member("conversations_before", conversations_before_);
    {
        std::lock_guard lock(mu_);
        b.member("grammar_tokens", grammar_tokens_).member("refused_tokens", refused_tokens_);
    }
    {
        std::lock_guard lock(pictures_mu_);
        b.member("pictures_read", pictures_read_).member("pictures_kept", static_cast<uint64_t>(pictures_.size()));
    }
    b.key("abilities").begin_array();
    Abilities can = settings_.abilities;
    for_each_ability(can, [&](std::string_view name, bool on) {
        if (on) b.string(name);
    });
    b.end_array().end_object();
    return s;
}

uint64_t FullEngine::trim(uint64_t bytes) {
    std::lock_guard lock(mu_);
    return settings_.abilities.trim ? conversations_.trim(bytes) : 0;
}

uint64_t FullEngine::routes(uint64_t since, size_t most, std::vector<Route>& out) const {
    std::lock_guard lock(mu_);
    if (routes_.empty()) return since;
    if (since == 0 || since > last_route_)   // the reader is new, or knew an earlier start
        since = last_route_ - std::min({last_route_, uint64_t{most}, uint64_t{kNewestRoutes}});
    for (const Route& r : routes_) {
        if (r.seq <= since) continue;
        if (most-- == 0) break;
        out.push_back(r), since = r.seq;
    }
    return since;
}

// ---- rounds --------------------------------------------------------------------------------------------------------

void FullEngine::run() {
    std::unique_lock lock(mu_);
    for (;;) {
        admit();
        double ms = settings_.round_ms;
        bool busy = false;
        for (const auto& j : slots_)
            if (j) busy = true, ms = std::max(ms, j->slow_ms);
        if (!busy) {
            if (quit_) return;
            wake_.wait(lock);
            continue;
        }
        if (hanging_) ms = static_cast<double>(kRoundLimit.count());
        // The round, for which a real engine waits here. Without the lock: others submit, cancel and ask meanwhile.
        lock.unlock();
        {
            Turn turn(turns_);
            if (ms > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms));
            else std::this_thread::yield();
        }
        lock.lock();
        if (hanging_) {
            give_up();
            continue;
        }
        ++rounds_;
        for (auto& j : slots_) {
            if (!j) continue;
            if (j->cancelled || quit_) end(std::move(j), FinishReason::cancelled);
            else if (j->reading()) read_some(*j);
            else write_some(*j);
        }
    }
}

// Takes requests from the queue into free slots. A cancelled one goes at once: it waits for no round.
void FullEngine::admit() {
    for (auto i = queue_.begin(); i != queue_.end();) {
        if (!(*i)->cancelled && !quit_) {
            ++i;
            continue;
        }
        end(std::move(*i), FinishReason::cancelled);
        i = queue_.erase(i);
    }
    for (size_t slot = 0; slot < slots_.size() && !queue_.empty(); ++slot) {
        if (slots_[slot]) continue;
        slots_[slot] = std::move(queue_.front());
        queue_.pop_front();
        Job& job = *slots_[slot];
        job.slot = static_cast<int32_t>(slot), job.started = Clock::now();
        // The last token of a prompt is always read: the first of the reply comes out of it.
        if (job.cache)
            job.cached = job.read = static_cast<int32_t>(
                conversations_.find(job.salt, job.keys, static_cast<size_t>(job.prompt_tokens) - 1));
        if (job.grammar && (job.grammar_start == GrammarStart::reply ||
                            (job.grammar_start == GrammarStart::after_thinking && !job.thinking && !job.may_think)))
            job.state = job.grammar->start();
        job.sink->progress({job.prompt_tokens, job.cached, job.read, 0});
    }
}

void FullEngine::read_some(Job& job) {
    job.read = std::min(job.prompt_tokens, job.read + kReadPerRound);
    job.read_end = job.latest = Clock::now();
    const double ms = ms_between(job.started, job.read_end);
    if (!job.reading()) job.prompt_ms = ms;
    job.sink->progress({job.prompt_tokens, job.cached, job.read, ms});
}

void FullEngine::write_some(Job& job) {
    ids_.clear(), wanted_.clear();
    bool predicted = false;
    const std::vector<int32_t> drafts = propose(job, predicted);
    std::optional<FinishReason> over;
    ++job.rounds, job.drafted += static_cast<int32_t>(drafts.size());
    for (size_t i = 0; !over && act(job, over); ++i) {
        const int32_t wanted = !job.forced.empty() ? job.forced.front()
                               : job.lost          ? -1
                               : job.at < job.script.size() ? job.script[job.at].value
                                                            : int32_t{kEnd};
        int32_t id = wanted;
        // The model could have opened a thinking and does not: the answer begins here.
        if (job.grammar && !job.state && job.grammar_start == GrammarStart::after_thinking && !job.thinking &&
            job.forced.empty() && wanted != kThink)
            job.state = job.grammar->start();
        if (job.state) {
            id = choose(*job.state, wanted, job.steered);
            if (id < 0) {
                job.error = "the grammar allows no token", over = FinishReason::failed;
                break;
            }
            ++grammar_tokens_, refused_tokens_ += id != wanted;
        }
        ids_.push_back(id), wanted_.push_back(wanted < 0 ? id : wanted);
        const bool kept = i < drafts.size() && drafts[i] == id;
        const bool copied = kept && predicted && job.predicted < job.prediction.size() &&
                            job.prediction[job.predicted] == id;
        job.drafts_kept += kept, job.prediction_kept += copied;
        over = written(job, wanted, id);
        if (!kept) break;   // the model has decided otherwise: what was drafted behind this is worth nothing
    }
    deliver(job);
    if (over) end(std::move(slots_[static_cast<size_t>(job.slot)]), *over);
}

// Drafts for the next tokens: from the prediction once the answer has begun, else from a drafter that knows what the
// model will write but for every third token. `predicted` says which.
std::vector<int32_t> FullEngine::propose(Job& job, bool& predicted) {
    std::vector<int32_t> drafts;
    if (!job.forced.empty()) return drafts;
    predicted = !job.thinking && job.predicted < job.prediction.size();
    for (size_t i = 0; i < kDrafts; ++i) {
        if (predicted) {
            if (job.predicted + i < job.prediction.size()) drafts.push_back(job.prediction[job.predicted + i]);
        } else if (!job.lost && job.at + i < job.script.size() && job.script[job.at + i].kind == Step::Kind::token) {
            const int32_t t = job.script[job.at + i].value;
            drafts.push_back(t % 3 ? t : int32_t{kEnd});
        }
    }
    if (!job.state) return drafts;
    // The grammar goes ahead with the drafts, which makes them tokens it allows, and comes back: what it accepts for
    // good are the tokens the model has chosen.
    drafts.resize(kDrafts, -1);
    int32_t ahead = 0;
    for (int32_t& d : drafts) {
        if (job.state->done() || (d = choose(*job.state, d, job.steered + ahead)) < 0 || !job.state->accept(d)) break;
        ++ahead;
    }
    job.state->rollback(ahead);
    drafts.resize(static_cast<size_t>(ahead));
    return drafts;
}

// Takes the steps of the script that are no tokens. False: the request writes nothing more in this round.
bool FullEngine::act(Job& job, std::optional<FinishReason>& over) {
    while (job.forced.empty() && !job.lost && job.at < job.script.size() && job.script[job.at].kind != Step::Kind::token) {
        const Step step = job.script[job.at++];
        if (step.kind == Step::Kind::slow) job.slow_ms = step.value;
        if (step.kind == Step::Kind::fail) job.error = "the script lets this request fail", over = FinishReason::failed;
        if (step.kind == Step::Kind::hang) hanging_ = true;
        if (over || hanging_) return false;
    }
    return true;
}

// The token `wanted` if the grammar allows it, else one that brings the reply to an end: what closes a string, an
// object, a list or a call first, then the first token that is no blank. -1: nothing is allowed.
int32_t FullEngine::choose(GrammarState& state, int32_t wanted, int32_t steered) {
    if (state.fill(bits_, allowed_, 64) < 0) {
        allowed_.clear();
        for (int32_t t = 0; t < front_.facts().vocab; ++t)
            if (bits_[static_cast<size_t>(t) >> 5] >> (t & 31) & 1) allowed_.push_back(t);
    }
    const auto allows = [&](int32_t t) { return std::ranges::binary_search(allowed_, t); };
    if (allowed_.empty()) return -1;
    if (wanted >= 0 && allows(wanted)) return wanted;
    constexpr int32_t kBytes = kControls;   // byte tokens stand in their order behind the control tokens
    for (const int32_t t : {int32_t{kEnd}, kBytes + '"', kBytes + '}', kBytes + ']', int32_t{kEndCall}})
        if (allows(t)) return t;
    const auto first = std::ranges::find_if(allowed_, [&](int32_t t) { return front_.token_bytes(t)[0] > ' '; });
    // Moving on after a while leaves what the first token alone would never end, like the a* of a pattern a*b.
    const size_t from = first == allowed_.end() ? 0 : static_cast<size_t>(first - allowed_.begin());
    return allowed_[(from + static_cast<size_t>(steered) / 8) % allowed_.size()];
}

// The next step after this token of the script, or the script's end.
void FullEngine::skip_past(Job& job, int32_t token) {
    while (job.at < job.script.size())
        if (const Step s = job.script[job.at++]; s.kind == Step::Kind::token && s.value == token) break;
    job.lost = false;
}

// One token has been written: moves everything on that follows the reply, and says whether it is over.
std::optional<FinishReason> FullEngine::written(Job& job, int32_t wanted, int32_t id) {
    const bool forced = !job.forced.empty(), own = !forced && !job.lost && id == wanted;
    if (own) job.at = std::min(job.at + 1, job.script.size());
    else if (forced && id == wanted) job.forced.pop_front();
    else job.forced.clear(), job.lost = true;
    job.steered += id != wanted;
    ++job.written;
    job.keys.push_back(id);
    if (settings_.abilities.routes) {
        const auto n = static_cast<uint32_t>(id);
        Route& r = routes_.emplace_back(Route{++last_route_, job.id, job.slot, id, {}});
        for (uint32_t layer = 0; layer < 2; ++layer) {
            const uint32_t first = (n * 5 + layer * 3) % 8;
            r.experts.push_back(static_cast<uint16_t>(first));
            r.experts.push_back(static_cast<uint16_t>((first + 1 + n / 8 % 7) % 8));
        }
        if (routes_.size() > kRoutesKept) routes_.pop_front();
    }

    if (id == kEnd || id == kStop || std::ranges::find(job.stop_ids, id) != job.stop_ids.end()) return FinishReason::stop;
    if (job.state) {
        if (!job.state->accept(id)) {
            job.error = "the grammar does not accept a token it has allowed";
            return FinishReason::failed;
        }
        if (job.state->done()) {
            if (job.grammar_start != GrammarStart::trigger) return FinishReason::stop;
            job.state.reset();
            if (job.lost) skip_past(job, kEndCall);
        }
    }
    if (job.thinking && id == kEndThink) {
        job.thinking = false;
        if (!own) skip_past(job, kEndThink);
        job.forced.assign(job.after_thinking.begin(), job.after_thinking.end());
        if (job.forced.empty() && job.grammar && job.grammar_start == GrammarStart::after_thinking)
            job.state = job.grammar->start();
    } else if (job.thinking) {
        ++job.thought, job.equal = id == job.last ? job.equal + 1 : 1, job.last = id;
        const bool too_long = job.think_budget > 0 && job.thought >= job.think_budget;
        const bool in_circles = job.think_loop > 0 && job.equal >= job.think_loop;
        if ((too_long || in_circles) && !job.wrapped_up) {
            job.wrapped_up = true;
            const std::span<const int32_t> words = front_.facts().wrap_up;
            const bool fits = too_long && job.written + std::ssize(words) < job.max_tokens;
            job.forced.assign(fits ? words.begin() : words.end() - 1, words.end());
        }
    } else {
        if (forced && job.forced.empty() && job.grammar && job.grammar_start == GrammarStart::after_thinking)
            job.state = job.grammar->start();
        if (!forced && job.grammar && !job.state && job.grammar_start == GrammarStart::trigger && id == job.grammar_trigger)
            job.state = job.grammar->start();
        if (job.may_think && id == kThink) job.thinking = true;
        if (id == kCall) job.in_call = true;
        if (id == kEndCall && std::exchange(job.in_call, false) && job.one_call) return FinishReason::stop;
        if (const size_t p = job.predicted; p < job.prediction.size()) {
            // Where the reply differs, it is found again in the prediction by its last two tokens.
            const auto rest = std::span(job.prediction).subspan(p);
            const auto found = std::ranges::search(rest, std::span(job.keys).last(2));
            if (rest[0] == id) ++job.predicted;
            else if (!found.empty()) job.predicted = p + static_cast<size_t>(found.end() - rest.begin());
        }
    }
    if (job.written >= std::min(job.max_tokens, settings_.context - job.prompt_tokens)) return FinishReason::length;
    return std::nullopt;
}

// Hands the round's tokens to the sink, with their probabilities if the request wants them: 1/2 for the token the model
// wanted, 1/4 for the next, and so on. A sink does not block, so the lock may be held.
void FullEngine::deliver(Job& job) {
    if (ids_.empty()) return;
    job.latest = Clock::now();
    if (job.first_token_s < 0) job.first_token_s = ms_between(job.submitted, job.latest) / 1000;
    info_.clear();
    if (job.top_logprobs >= 0) {
        constexpr float kHalf = -0.693147f;
        const auto n = static_cast<size_t>(job.top_logprobs);
        alternatives_.resize(ids_.size() * n);
        for (size_t i = 0; i < ids_.size(); ++i) {
            const std::span<NibAlternative> top = std::span(alternatives_).subspan(i * n, n);
            for (size_t k = 0; k < n; ++k)
                top[k] = {(wanted_[i] + static_cast<int32_t>(k) * 7) % front_.facts().vocab,
                          kHalf * static_cast<float>(k + 1)};
            info_.push_back({ids_[i] == wanted_[i] ? kHalf : -20.0f, top});
        }
    }
    job.sink->tokens(ids_, info_);
}

void FullEngine::end(std::unique_ptr<Job> job, FinishReason reason) {
    if (job->cache && reason != FinishReason::failed && job->read > 0) {
        job->keys.resize(static_cast<size_t>(job->read + job->written));   // of a prompt that was not read to its end
        conversations_.keep(job->salt, std::move(job->keys));
    }
    Finish f;
    f.reason = reason, f.slot = job->slot;
    f.prompt_tokens = job->prompt_tokens, f.cached_tokens = job->cached;
    f.written = f.decoded = job->written;
    f.drafted = job->drafted, f.drafts_kept = job->drafts_kept, f.prediction_kept = job->prediction_kept;
    f.prompt_ms = std::max(0.0, job->prompt_ms), f.write_ms = job->written ? ms_between(job->read_end, job->latest) : 0;
    f.error = job->error;
    job->sink->done(f);
}

// The round has not ended. A real engine must not touch the GPU again, so everything ends here, until the engine is
// closed.
void FullEngine::give_up() {
    failed_ = true, hanging_ = false;
    for (auto& j : slots_)
        if (j) queue_.push_back(std::move(j));
    for (auto& j : queue_) {
        j->error = "a round did not end, the engine has stopped";
        end(std::move(j), FinishReason::failed);
    }
    queue_.clear();
}

}  // namespace fake_full
