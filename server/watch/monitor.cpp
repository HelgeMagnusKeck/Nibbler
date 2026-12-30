// monitor.cpp - the last requests and the totals of monitor.h.
#include "server/watch/monitor.h"

#include "sdk/json/builder.h"
#include "server/base/base.h"

namespace nibbler::watch {

void LimitedText::add(std::string_view piece, size_t limit) {
    if (cut || piece.empty()) return;
    for (size_t i = 0; i < piece.size(); ++i) {
        const bool lead = (static_cast<unsigned char>(piece[i]) & 0xC0) != 0x80;
        if (lead) {
            if (chars == limit) {
                cut = true;
                text.append(piece.data(), i);
                return;
            }
            ++chars;
        }
    }
    text += piece;
}

std::string request_text(const json::Value& request) {
    std::string s;
    json::dump(request, s, {.ensure_ascii = false, .indent = std::string_view("  ")});
    return s;
}

std::string tools_text(const json::Value& tools) {
    std::string s;
    json::Builder j(s);
    j.begin_array();
    size_t n = 0;
    for (const json::Value& tool : tools.items()) {
        if (++n > kMonitorTools) break;
        const json::Value& f = tool["function"].is_object() ? tool["function"] : tool;
        std::string about(f["description"].as_string());
        cut_chars(about, 500);
        j.begin_object().member("name", f["name"].as_string()).member("description", about).key("params").begin_array();
        const json::Value& parameters = f["parameters"];
        for (const json::Member& p : parameters["properties"].members()) {
            bool required = false;
            for (const json::Value& name : parameters["required"].items()) required |= name.as_string() == p.key;
            about = p.value["description"].as_string();
            cut_chars(about, 200);
            j.begin_object().member("name", p.key).key("type");
            const json::Value& type = p.value["type"];
            if (type.is_string()) j.string(type.as_string());
            else j.null();
            j.member("required", required).member("description", about).end_object();
        }
        j.end_array().end_object();
    }
    j.end_array();
    return s;
}

std::shared_ptr<MonitorRecord> Monitor::open(std::string_view path, double started_at) {
    auto r = std::make_shared<MonitorRecord>();
    r->id = random_hex(12);
    r->path = path;
    r->started_at = started_at;
    std::lock_guard lock(mu_);
    records_.push_front(r);
    while (records_.size() > kMonitorRecords) {
        bool dropped = false;
        for (auto it = records_.end(); it != records_.begin();) {
            --it;
            bool finished;
            {   // let go of the record's mutex before the record may go
                std::lock_guard record((*it)->mu);
                finished = (*it)->finished_at >= 0;
            }
            if (finished) {
                records_.erase(it);
                dropped = true;
                break;
            }
        }
        if (!dropped) break;
    }
    return r;
}

namespace {

void text_or_null(json::Builder& j, std::string_view name, std::string_view text) {
    if (text.empty()) j.member(name, nullptr);
    else j.member(name, text);
}

void seconds_or_null(json::Builder& j, std::string_view name, bool known, double seconds) {
    if (known) j.member(name, round_to(seconds, 3));
    else j.member(name, nullptr);
}

// What the list has of a record: everything but its long texts, its tools and its calls.
void head_members(json::Builder& j, const MonitorRecord& r) {
    j.member("id", r.id).member("path", r.path);
    text_or_null(j, "asked", r.asked);
    text_or_null(j, "model", r.model);
    j.member("started_at", r.started_at);
    if (r.finished_at >= 0) j.member("finished_at", r.finished_at);
    else j.member("finished_at", nullptr);
    j.member("state", r.state).member("stream", r.stream).key("response_format").raw(r.response_format);
}

void tail_members(json::Builder& j, const MonitorRecord& r) {
    if (r.error.empty()) j.member("error", nullptr);
    else j.key("error").begin_object().member("message", r.error).end_object();
    if (r.http_status) j.member("http_status", static_cast<int64_t>(r.http_status));
    else j.member("http_status", nullptr);
    j.key("usage").raw(r.usage).key("timings").raw(r.timings);
    seconds_or_null(j, "wallclock_s", r.finished_at >= 0, r.finished_at - r.started_at);
    seconds_or_null(j, "first_token_s", r.first_token_s >= 0, r.first_token_s);
    if (r.has_seed) j.member("seed", r.seed);
    else j.member("seed", nullptr);
}

}  // namespace

std::string Monitor::list_json() const {
    std::string s;
    json::Builder j(s);
    j.begin_object().key("requests").begin_array();
    int64_t in_flight = 0;
    std::lock_guard lock(mu_);
    for (const auto& record : records_) {
        const MonitorRecord& r = *record;
        std::lock_guard record_lock(record->mu);
        if (r.finished_at < 0) ++in_flight;
        j.begin_object();
        head_members(j, r);
        j.member("input_truncated", r.input.cut)
            .member("output_truncated", r.output.cut)
            .member("reasoning_truncated", r.reasoning.cut)
            .member("response_truncated", r.response.cut)
            .member("tool_calls_truncated", r.calls_cut);
        tail_members(j, r);
        j.end_object();
    }
    j.end_array().member("in_flight", in_flight).member("capacity", static_cast<int64_t>(kMonitorRecords)).end_object();
    return s;
}

bool Monitor::detail_json(std::string_view id, std::string& out) const {
    std::shared_ptr<MonitorRecord> found;
    {
        std::lock_guard lock(mu_);
        for (const auto& r : records_)
            if (r->id == id) {
                found = r;
                break;
            }
    }
    if (!found) return false;
    const MonitorRecord& r = *found;
    std::lock_guard lock(found->mu);
    json::Builder j(out);
    j.begin_object();
    head_members(j, r);
    j.member("input", r.input.text).member("input_truncated", r.input.cut);
    j.member("output", r.output.text).member("output_truncated", r.output.cut);
    j.member("reasoning", r.reasoning.text).member("reasoning_truncated", r.reasoning.cut);
    j.member("response", r.response.text).member("response_truncated", r.response.cut);
    j.key("tools").raw(r.tools).key("tool_calls").begin_array();
    for (const auto& c : r.calls)
        j.begin_object().member("id", c.id).member("name", c.name).member("arguments", c.arguments.text).end_object();
    j.end_array().member("tool_calls_truncated", r.calls_cut);
    tail_members(j, r);
    j.end_object();
    return true;
}

size_t Monitor::clear() {
    std::lock_guard lock(mu_);
    std::erase_if(records_, [](const std::shared_ptr<MonitorRecord>& r) {
        std::lock_guard record_lock(r->mu);
        return r->finished_at >= 0;
    });
    return records_.size();
}

std::vector<std::shared_ptr<MonitorRecord>> Monitor::snapshot() const {
    std::lock_guard lock(mu_);
    return {records_.begin(), records_.end()};
}

Metrics::Metrics(double since) : since_(static_cast<int64_t>(since)) {}

void Metrics::add(const FinishedRequest& r) {
    std::lock_guard lock(mu_);
    last_.push_front(r);
    if (last_.size() > 12) last_.pop_back();
    ++requests_;
    prompt_ += r.prompt_tokens;
    reused_ += r.reused;
    written_ += r.output_tokens;
    prompt_ms_ += r.prompt_ms;
    decode_ms_ += r.decode_ms;
    if (r.model.empty()) return;
    ModelTotals& m = models_[r.model];
    ++m.requests;
    m.prompt += r.prompt_tokens;
    m.cached += r.reused;
    m.output += r.output_tokens;
}

std::string Metrics::json(std::string_view engine) const {
    std::string s;
    json::Builder j(s);
    std::lock_guard lock(mu_);
    j.begin_object().key("requests").begin_array();
    for (const FinishedRequest& r : last_) {
        j.begin_object().member("id", r.id).member("path", r.path);
        text_or_null(j, "model", r.model);
        if (r.slot >= 0) j.member("slot", r.slot);
        else j.member("slot", nullptr);
        j.member("time", r.time).member("duration_s", round_to(r.duration_s, 3)).member("finish", r.finish);
        j.member("prompt_tokens", r.prompt_tokens).member("reused", r.reused).member("output_tokens", r.output_tokens);
        j.member("prompt_ms", round_to(r.prompt_ms, 1));
        if (r.decode_tok_s >= 0) j.member("decode_tok_s", round_to(r.decode_tok_s, 1));
        else j.member("decode_tok_s", nullptr);
        // Readers of this format expect these three; nothing here measures them.
        j.member("hit_rate", nullptr).member("pcie_share", nullptr).member("ssd_share", nullptr);
        j.member("drafts_offered", r.drafts_offered).member("drafts_accepted", r.drafts_accepted);
        seconds_or_null(j, "ttft_s", r.ttft_s >= 0, r.ttft_s);
        j.member("draft_len", round_to(r.draft_len, 2)).end_object();
    }
    j.end_array();
    j.key("totals").begin_object().member("since", since_).member("requests", requests_).member("prompt", prompt_);
    j.member("reused", reused_).member("written", written_);
    j.member("prompt_ms", prompt_ms_).member("decode_ms", decode_ms_);
    // The prices of the same format: a model on one's own computer costs nothing per token.
    j.member("cost_input_per_million", 0).member("cost_output_per_million", 0);
    j.member("cost_cache_write_per_million", 0).member("cost_cache_hit_per_million", 0).member("cost_usd", 0.0);
    j.end_object().key("models").begin_object();
    for (const auto& [id, m] : models_) {
        j.key(id).begin_object().member("requests", m.requests).member("prompt_tokens", m.prompt);
        j.member("cached_tokens", m.cached).member("output_tokens", m.output).end_object();
    }
    j.end_object();
    if (!engine.empty()) j.key("engine").raw(engine);
    j.end_object();
    return s;
}

}  // namespace nibbler::watch
