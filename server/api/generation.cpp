// generation.cpp - runs one request (generation.h).
//
// The server can take part in a reply: it ends a thinking that has become too long when the engine cannot, writes the
// opening of a call the client demands, and mends the beginning of a call the model writes wrongly. Then the running
// pass is cancelled and another one continues behind what has been written so far (Request::more), which costs little
// because the engine still has the conversation. The client sees one reply.
#include "server/api/generation.h"

#include <algorithm>
#include <vector>

#include "sdk/text/utf8.h"
#include "server/api/reply.h"
#include "server/api/stops.h"
#include "server/base/base.h"

namespace nibbler::api {

namespace {

using dialects::Api;
using watch::MonitorRecord;

constexpr std::chrono::milliseconds kLook{10};   // how often a waiting reply looks whether its client is there
constexpr double kKeepAliveMs = 10'000;          // a stream that says nothing for this long gets a sign of life

std::string_view api_name(Api api) {
    return api == Api::messages ? "anthropic" : api == Api::responses ? "responses" : "openai";
}

class Generation {
public:
    Generation(Service& s, Job job, MonitorRecord& record, http::Response& out)
        : s_(s), job_(std::move(job)), f_(*job_.fields), facts_(job_.front->facts()), record_(record), out_(out),
          writer_(*job_.writer), stops_(f_.stops), chat_(job_.api != Api::completions) {
        if (chat_) parser_ = job_.front->parser(*job_.prompt);
        // A grammar writes calls right by itself.
        guard_calls_ = job_.tools && !job_.grammar && facts_.calls.open >= 0 && !facts_.calls.opening.empty();
        thinking_ = chat_ && (job_.prompt->thinking || job_.prompt->may_think);
        log_probabilities_ = f_.logprobs;
    }
    // A way out while the engine still has the request (an exception): the engine is told, and what it writes into
    // lives until it is done.
    ~Generation() {
        if (submitted_) {
            lease_->engine().cancel(request_);
            Reply::News news;
            while (!reply_->take(news, kLook)) {}
            pass_over();
        }
        if (taken_ && !ended_counted_) ++s_.counts.ended;
    }
    Generation(const Generation&) = delete;
    Generation& operator=(const Generation&) = delete;

    Checked<void> run(Preparing& preparing) {
        std::string id(writer_.id());
        out_.header("X-Request-Id", id);
        auto lease = s_.models.acquire(*job_.model, job_.load, [&] { return still_waiting(); });
        if (!lease) return refuse(Problem(lease.error()));
        lease_.emplace(std::move(*lease));
        ends_thinking_ = lease_->need().abilities.ends_thinking;
        if (lease_->engine().status().failed)
            return refuse(Problem(503, "server_error", "the model has stopped working: unload it (POST /models/unload), and "
                                                       "the next request loads it again"));
        if (job_.media)
            if (const auto r = lease_->engine().prepare(*job_.prompt, f_.cache); !r) return refuse(Problem(r.error()));
        if (const auto r = submit(); !r) return refuse(Problem(r.error()));
        ++s_.counts.taken;
        taken_ = true;
        preparing.done();   // only now: the request is always in one of the counts
        if (f_.stream) {
            begin_stream();
            writer_.begin(text_);
            send();
        }
        while (one_pass()) {
            if (const auto r = submit(); !r) {
                total_.reason = FinishReason::failed;
                failure_ = Problem(r.error());
                finish();
                break;
            }
        }
        return {};
    }

private:
    // ---- waiting for the model ----------------------------------------------------------------------------------

    // While the model is loaded: a stream says something now and then, so that nobody gives the connection up.
    bool still_waiting() {
        if (out_.cancelled()) return false;
        if (!f_.stream || mono_ms() - last_sent_ < kKeepAliveMs) return true;
        begin_stream();
        text_ = ": waiting for the model\n\n";
        send();
        return !gone_;
    }

    static Problem stopping() { return Problem(503, "server_error", "the server is stopping"); }

    void begin_stream() {
        if (streaming_) return;
        streaming_ = true;
        out_.header("Cache-Control", "no-cache");
        out_.header("X-Accel-Buffering", "no");   // nginx would hold the events back
        if (!out_.begin_events()) gone_ = true;
    }

    // Nothing has been generated. A stream that has begun hears it here, everybody else gets an HTTP error.
    Checked<void> refuse(Problem p) {
        if (!streaming_) return std::unexpected(std::move(p));
        text_.clear();
        writer_.begin(text_);
        writer_.failed(text_, p.message);
        send();
        return std::unexpected(std::move(p));
    }

    // ---- passes -------------------------------------------------------------------------------------------------

    Result<> submit() {
        const Abilities& can = lease_->need().abilities;
        Request r;
        r.prompt = job_.prompt.get();
        r.more = written_;
        r.max_tokens = job_.max_tokens - generated_;
        r.sampling = f_.sampling;
        if (log_probabilities_) r.top_logprobs = f_.top_logprobs;
        r.cache_salt = f_.cache_salt;
        r.cache = f_.cache;
        r.watched = job_.watched;
        r.prediction = job_.prediction;
        if (thinking_ && ends_thinking_ && passes_ == 0) {
            r.think_budget = job_.think.budget;
            r.think_loop = job_.think.loop;
        }
        // The engine cannot write what follows the thinking: it stops there, and the server does.
        if (thinking_ && !ends_thinking_ && !job_.prompt->after_thinking.empty()) r.stop_ids = std::span(&facts_.think_close, 1);
        // Only where the engine knows whether a call belongs to the thinking.
        engine_stops_at_call_ = r.one_call = job_.one_call && can.one_call && (ends_thinking_ || !thinking_);
        if (job_.grammar) {
            r.grammar = job_.grammar;
            r.grammar_start = job_.grammar_start;
            r.grammar_trigger = job_.grammar_trigger;
            if (passes_ > 0 && !thinking_ && r.grammar_start == GrammarStart::after_thinking) r.grammar_start = GrammarStart::reply;
        }
        reply_ = std::make_unique<Reply>();
        const auto request = lease_->engine().submit(r, reply_.get());
        if (!request) return std::unexpected(request.error());
        request_ = *request;
        submitted_ = true;
        ++passes_;
        s_.started(*job_.model, request_, {record_.started_at, std::string(job_.path), std::string(job_.asked), job_.max_tokens,
                                           api_name(job_.api)});
        return {};
    }

    void pass_over() {
        submitted_ = false;
        s_.ended(*job_.model, request_);
    }

    // Delivers one pass. True: another one follows.
    bool one_pass() {
        Reply::News news;
        bool cancelled = false, slot_known = false;
        int32_t last = -1;   // the last token that was read
        for (;;) {
            const bool over = reply_->take(news, kLook);
            if (!gone_ && out_.cancelled()) gone_ = true;
            if (!stopped_ && s_.stopping) stopped_ = true;
            if (!slot_known && (news.has_progress || !news.ids.empty())) slot_known = note_slot();
            if (news.has_progress) progress(news.progress);
            if (!news.ids.empty()) tokens(news, last);
            // At once, not after the next wait: what the engine writes from here on is thrown away.
            if ((gone_ || stopped_ || cut_ || stops_.hit()) && !cancelled && !over) {
                lease_->engine().cancel(request_);
                cancelled = true;
            }
            if (over) break;
            if (f_.stream && !gone_ && text_.empty() && mono_ms() - last_sent_ >= kKeepAliveMs) writer_.keepalive(text_);
            send();
        }
        const Finish end = reply_->finish();
        pass_over();
        add_up(end);
        if (stopped_ && !gone_ && end.reason == FinishReason::cancelled && !stops_.hit()) {
            total_.reason = FinishReason::failed;
            failure_ = stopping();
        }
        if (total_.reason == FinishReason::failed || gone_ || stops_.hit()) return finish(), false;
        if (!own_.empty()) {
            write_own();
        } else if (engine_stops_at_call_ && end.reason == FinishReason::stop && last == facts_.calls.close && last >= 0 &&
                   !call_done_ && !reply_ended_ && !cut_) {
            // The engine stopped at the end of something that is no call for the client. The model goes on from there.
            thinking_ = parser_->thinking();
        } else {
            return finish(), false;
        }
        if (generated_ >= job_.max_tokens || reply_ended_) {
            if (!reply_ended_) total_.reason = FinishReason::length;
            return finish(), false;
        }
        send();
        return true;
    }

    // ---- what the engine reports --------------------------------------------------------------------------------

    bool note_slot() {
        const Status st = lease_->engine().status();
        for (size_t i = 0; i < st.slots.size(); ++i) {
            if (st.slots[i].request != request_) continue;
            std::lock_guard lock(record_.mu);
            record_.slot = static_cast<int32_t>(i);
            return true;
        }
        return false;
    }

    void progress(const Progress& p) {
        {
            std::lock_guard lock(record_.mu);
            if (record_.state == "queued") record_.state = "generating";
        }
        if (passes_ > 1) return;   // a later pass reads what this reply has written, not the client's prompt
        read_ = p;
        if (f_.stream) writer_.progress(text_, p);
    }

    void tokens(const Reply::News& news, int32_t& last) {
        const bool first = first_token_ms_ < 0;
        if (first) {
            first_token_ms_ = mono_ms();
            first_token_s_ = unix_now() - record_.started_at;
            writer_.prompt_read(text_);
            std::lock_guard lock(record_.mu);
            record_.first_token_s = first_token_s_;
            record_.state = "generating";
        }
        rounds_ += news.rounds;
        const std::span<const int32_t> after = job_.prompt->after_thinking;
        for (size_t i = 0; i < news.ids.size() && !reply_ended_ && !cut_ && !stops_.hit(); ++i) {
            const int32_t id = news.ids[i];
            const bool ends = std::ranges::find(facts_.end_ids, id) != facts_.end_ids.end();
            if (!chat_) {
                ++generated_;
                if (i < news.info.size() && !ends) token_probability(id, news, i);
                raw_token(id, ends);
                continue;
            }
            const bool in_thinking = parser_->thinking();
            // The token behind the beginning of a call: the call can only be read with the right one.
            if (std::exchange(call_begun_, false) && id != facts_.calls.opening.front()) {
                cut(facts_.calls.opening);
                break;
            }
            // A demanded call, and the model neither opens a thinking before it nor begins it. An opening of several
            // tokens names the function: the server writes it even when the model begins the same way.
            if (generated_ == 0 && job_.prompt->may_think && !after.empty() && id != facts_.think_open &&
                (id != after.front() || after.size() > 1)) {
                cut(after);
                break;
            }
            // The turn ends inside the thinking: it is closed, and the model gets to answer. The token does not count.
            if (thinking_ && in_thinking && ends) {
                cut(std::span(&facts_.think_close, 1), true);
                break;
            }
            ++generated_;
            written_.push_back(id);
            if (i < news.info.size() && !ends && id != facts_.think_open && id != facts_.think_close)
                token_probability(id, news, i);
            read(id, in_thinking);
            last = id;
            call_begun_ = guard_calls_ && id == facts_.calls.open && !in_thinking && !reply_ended_;
            if (call_done_) cut_ = true;
            else if (!ends_thinking_ && thinking_ && in_thinking) watch_thinking(id);
        }
        if (first) first_batch_ = generated_;
        const dialects::Timings now = timings_now();
        if (f_.timings_per_token) writer_.timings(now);
        std::string json = dialects::timings_json(now);
        std::lock_guard lock(record_.mu);
        record_.timings = std::move(json);
        record_.output_tokens = generated_;
    }

    // One token of a chat reply: what it says goes to the client.
    void read(int32_t id, bool in_thinking) {
        reply_ended_ = parser_->push(id, events_);
        if (in_thinking || parser_->thinking()) ++reasoning_tokens_;   // with the tokens around it
        deliver();
    }

    // After a token of the thinking, for an engine that does not look after it.
    void watch_thinking(int32_t id) {
        if (!parser_->thinking()) {
            thinking_ = false;
            if (!job_.prompt->after_thinking.empty()) cut({}, true);
            return;
        }
        ++thought_;
        repeated_ = id == last_thought_ ? repeated_ + 1 : 1;
        last_thought_ = id;
        if (job_.think.budget > 0 && thought_ >= job_.think.budget) cut(job_.think.wrap_up, true);
        else if (job_.think.loop > 0 && repeated_ >= job_.think.loop) cut(std::span(&facts_.think_close, 1), true);
    }

    // This pass is over: the server writes `ids`, after a thinking also the opening of a demanded call.
    void cut(std::span<const int32_t> ids, bool ends_thinking = false) {
        own_.assign(ids.begin(), ids.end());
        if (ends_thinking) own_.insert(own_.end(), job_.prompt->after_thinking.begin(), job_.prompt->after_thinking.end());
        cut_ = true;
    }
    void write_own() {
        for (const int32_t id : own_) {
            if (generated_ >= job_.max_tokens || reply_ended_) break;
            ++generated_;
            written_.push_back(id);
            read(id, parser_->thinking());
        }
        own_.clear();
        cut_ = false;
        thinking_ = parser_->thinking();
    }

    void add_up(const Finish& f) {
        failure_.message = f.error;
        if (passes_ == 1) {
            total_ = f;
            return;
        }
        // Reading its own words again is part of writing the reply.
        total_.reason = f.reason, total_.slot = f.slot;
        total_.write_ms += f.prompt_ms + f.write_ms;
        total_.decoded += f.decoded, total_.written += f.written;
        total_.drafted += f.drafted, total_.drafts_kept += f.drafts_kept, total_.prediction_kept += f.prediction_kept;
    }

    // ---- what goes to the client --------------------------------------------------------------------------------

    void send() {
        if (f_.stream && !gone_ && !text_.empty()) {
            if (!out_.write(text_)) gone_ = true;
            last_sent_ = mono_ms();
        }
        text_.clear();
    }

    void say(bool reasoning, std::string_view text) {
        if (text.empty()) return;
        {
            std::lock_guard lock(record_.mu);
            (reasoning ? record_.reasoning : record_.output).add(text, watch::kMonitorChars);
        }
        writer_.text(text_, reasoning, text);
    }
    // No stop string reaches across what is not text of the answer.
    void release_held() {
        std::string held;
        stops_.flush(held);
        say(false, held);
    }

    void deliver() {
        for (const Event& e : events_) {
            if (stops_.hit()) break;
            switch (e.kind) {
            case EventKind::content: {
                std::string text;
                stops_.push(e.text, text);
                say(false, text);
                break;
            }
            case EventKind::reasoning:
                release_held();
                say(true, e.text);
                break;
            case EventKind::tool_start: {
                release_held();
                ++calls_begun_;
                const std::string id = dialects::new_call_id();
                {
                    std::lock_guard lock(record_.mu);
                    if (record_.calls.size() < watch::kMonitorCalls) record_.calls.push_back({id, std::string(e.name), {}});
                    else record_.calls_cut = true;
                }
                writer_.call_start(text_, e.call, id, e.name);
                break;
            }
            case EventKind::tool_args: {
                {
                    std::lock_guard lock(record_.mu);
                    if (e.call < record_.calls.size()) record_.calls[e.call].arguments.add(e.text, watch::kMonitorChars);
                }
                writer_.call_args(text_, e.call, e.text);
                break;
            }
            case EventKind::tool_end:
                writer_.call_end(text_, e.call, e.complete, e.text, e.raw);
                calls_ += e.complete;
                call_done_ = call_done_ || (job_.one_call && e.complete);
                break;
            }
        }
        events_.clear();
    }

    // A text completion: the tokens as they are.
    void raw_token(int32_t id, bool ends) {
        if (ends) {
            reply_ended_ = end_token_ = true;
            return;
        }
        std::string piece, text;
        utf8_.push(job_.front->token_bytes(id), piece);
        stops_.push(piece, text);
        say(false, text);
    }

    void token_probability(int32_t id, const Reply::News& news, size_t i) {
        const Reply::News::Info& info = news.info[i];
        best_.clear();
        for (const NibAlternative& a : std::span(news.top).subspan(info.first, info.count))
            best_.push_back({job_.front->token_bytes(a.id), a.logprob});
        writer_.token({job_.front->token_bytes(id), info.logprob}, best_);
    }

    // ---- the end -----------------------------------------------------------------------------------------------

    int64_t prompt_tokens() const { return static_cast<int64_t>(job_.prompt->ids.size()); }

    // While the reply runs: the speed counts from the first tokens' arrival, so without those.
    dialects::Timings timings_now() const {
        dialects::Timings t;
        t.cached = read_.cached;
        t.read = std::max<int64_t>(0, prompt_tokens() - read_.cached);
        t.read_ms = read_.ms;
        t.written = generated_;
        t.write_ms = mono_ms() - first_token_ms_;
        t.rated = generated_ - first_batch_;
        return t;
    }

    void finish() {
        if (std::exchange(ended_counted_, true) == false) ++s_.counts.ended;   // before the client can know of the end
        const bool failed = total_.reason == FinishReason::failed;
        if (failed && failure_.message.empty()) failure_.message = "the engine failed";
        std::string_view reason = "error";
        if (!failed) {
            if (chat_ && !reply_ended_) {
                parser_->finish(events_);
                deliver();
            } else if (!chat_) {
                std::string piece, text;
                utf8_.finish(piece);
                stops_.push(piece, text);
                say(false, text);
            }
            if (!stops_.hit()) release_held();
            // A call the limit cut off is no reason to run the others.
            reason = stops_.hit() ? "stop" : call_done_ ? "tool_calls"
                     : total_.reason == FinishReason::length ? "length"
                     : calls_ > 0 && calls_ == calls_begun_ ? "tool_calls" : "stop";
        }
        dialects::Timings t;
        t.cached = total_.cached_tokens;
        t.read = std::max<int64_t>(0, prompt_tokens() - total_.cached_tokens);
        t.read_ms = total_.prompt_ms;
        t.written = generated_;
        t.write_ms = total_.write_ms;
        t.rated = total_.decoded > 1 ? total_.decoded : 0;
        t.drafted = total_.drafted, t.drafts_kept = total_.drafts_kept;
        const std::string timings = dialects::timings_json(t);

        dialects::End end;
        end.reason = reason;
        end.stop = stops_.which();
        end.prompt_tokens = prompt_tokens();
        end.cached_tokens = total_.cached_tokens;
        end.completion_tokens = generated_ - (end_token_ ? 1 : 0);
        end.reasoning_tokens = reasoning_tokens_;
        end.prediction_tokens = job_.prediction_tokens;
        end.prediction_kept = std::clamp<int64_t>(total_.prediction_kept, 0, job_.prediction_tokens);
        end.timings = timings;

        std::string body;
        int status = 200;
        if (f_.stream) {
            if (failed) writer_.failed(text_, failure_.message);
            else writer_.finish(text_, end);
            send();
        } else {
            if (failed) status = failure_.status, body = problem_body(failure_, job_.api);
            else body = writer_.body(end);
            if (!gone_) send_json(out_, status, body);
        }
        record(end, reason, failed, status, body);
    }

    void record(const dialects::End& end, std::string_view reason, bool failed, int status, std::string_view body) {
        const double now = unix_now();
        const bool left = gone_ && !failed && total_.reason == FinishReason::cancelled;
        std::string usage = dialects::usage_json(end);
        {
            std::lock_guard lock(record_.mu);
            record_.finished_at = now;
            record_.state = failed ? "error" : left ? "cancelled" : "completed";
            record_.error = failure_.message;
            record_.http_status = status;
            record_.usage = std::move(usage);
            record_.timings = end.timings;
            record_.output_tokens = generated_;
            if (total_.slot >= 0) record_.slot = total_.slot;
            record_.response.add(body, watch::kMonitorChars);
        }
        watch::FinishedRequest r;
        r.id = record_.id, r.path = record_.path;
        r.model = record_.model;
        r.finish = left ? "cancelled" : reason;
        r.slot = total_.slot;
        r.time = record_.started_at, r.duration_s = now - record_.started_at;
        r.prompt_tokens = static_cast<int32_t>(end.prompt_tokens), r.reused = total_.cached_tokens, r.output_tokens = generated_;
        r.prompt_ms = total_.prompt_ms, r.decode_ms = total_.write_ms;
        // One token has a delay, not a speed.
        if (total_.decoded > 1 && total_.write_ms > 0) r.decode_tok_s = total_.decoded * 1000.0 / total_.write_ms;
        r.ttft_s = first_token_s_;
        r.drafts_offered = total_.drafted, r.drafts_accepted = total_.drafts_kept;
        r.draft_len = rounds_ > 0 ? static_cast<double>(total_.drafts_kept) / rounds_ : 0;
        s_.metrics.add(r);
    }

    Service& s_;
    Job job_;
    const Fields& f_;
    const Facts& facts_;
    MonitorRecord& record_;
    http::Response& out_;
    dialects::Writer& writer_;
    std::unique_ptr<Parser> parser_;        // null for a text completion
    StopMatcher stops_;
    text::Utf8Stream utf8_;                 // a text completion's
    const bool chat_;
    bool guard_calls_ = false, log_probabilities_ = false;

    std::optional<models::Table::Lease> lease_;
    std::unique_ptr<Reply> reply_;          // of the running pass
    uint64_t request_ = 0;                  // the engine's number for it
    bool submitted_ = false;                // the engine has it
    int32_t passes_ = 0;
    bool ends_thinking_ = false;            // Abilities::ends_thinking
    bool engine_stops_at_call_ = false;

    std::vector<int32_t> written_;          // the reply so far, what the server wrote included
    std::vector<int32_t> own_;              // what the server writes next
    bool cut_ = false;                      // the rest of the pass is dropped
    bool thinking_ = false;                 // the reply is in the thinking the prompt began, or may open one
    bool call_begun_ = false;               // the last token was the beginning of a call
    bool call_done_ = false;                // the one call the reply may have is there
    bool reply_ended_ = false, end_token_ = false;
    int64_t thought_ = 0;
    int32_t repeated_ = 0, last_thought_ = -1;

    std::string text_;                      // events not sent yet
    std::vector<Event> events_;
    std::vector<dialects::TokenLogprob> best_;
    bool streaming_ = false, gone_ = false, stopped_ = false;   // the client has left; the server ends
    double last_sent_ = mono_ms();

    int32_t generated_ = 0, reasoning_tokens_ = 0, first_batch_ = 0, rounds_ = 0;
    int32_t calls_begun_ = 0, calls_ = 0;   // calls_: complete ones
    double first_token_ms_ = -1, first_token_s_ = -1;
    Progress read_;
    Finish total_;                          // of all passes
    Problem failure_{500, "server_error", {}};   // of a reply that failed
    bool taken_ = false, ended_counted_ = false;
};

}  // namespace

Checked<void> answer(Service& s, Job job, MonitorRecord& record, Preparing& preparing, http::Response& out) {
    return Generation(s, std::move(job), record, out).run(preparing);
}

}  // namespace nibbler::api
