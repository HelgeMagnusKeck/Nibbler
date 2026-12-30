// monitor_tests.cpp - the request monitor and the totals (server/watch/monitor.h), the answer of the experts view
// (server/watch/routes.h) and the stable order of tools (server/api/tool_order.h).
#include <algorithm>
#include <atomic>
#include <thread>

#include "server/api/tool_order.h"
#include "server/watch/monitor.h"
#include "server/watch/routes.h"
#include "tests/watch/check.h"

namespace nibbler::watch::test {

namespace {

void finish(MonitorRecord& r, double at) {
    std::lock_guard lock(r.mu);
    r.state = "completed";
    r.finished_at = at;
}

void limited_text() {
    LimitedText t;
    t.add("a\xC3\xBC", 4);
    t.add("", 4);
    t.add("\xE2\x82\xACz", 4);
    expect(t.text == "a\xC3\xBC\xE2\x82\xACz" && t.chars == 4 && !t.cut, "a text of just the limit is whole");
    t.add("\xC3\xBC", 4);
    t.add("b", 4);
    expect(t.text == "a\xC3\xBC\xE2\x82\xACz" && t.cut, "a longer text is cut between characters and stays cut");
}

void record_json() {
    Monitor m;
    json::Document d;
    expect(m.list_json() == R"({"requests":[],"in_flight":0,"capacity":100})", "an empty monitor: %s", m.list_json().c_str());

    auto r = m.open("/v1/chat/completions", 1000.25);
    expect(r->id.size() == 12, "an id");
    const std::string list = m.list_json();
    expect(d.parse(list), "the list is JSON");
    const json::Value& row = d.root()["requests"][0];
    const std::string head = "id,path,asked,model,started_at,finished_at,state,stream,response_format";
    const std::string tail = "error,http_status,usage,timings,wallclock_s,first_token_s,seed";
    expect(keys(row) == head + ",input_truncated,output_truncated,reasoning_truncated,response_truncated,"
                               "tool_calls_truncated," + tail,
           "the members of a row: %s", keys(row).c_str());
    expect(row["state"].as_string() == "queued" && row["asked"].is_null() && row["model"].is_null() &&
               row["finished_at"].is_null() && row["error"].is_null() && row["seed"].is_null() &&
               d.root()["in_flight"].as_int64() == 1,
           "a new record: %s", list.c_str());
    {
        std::lock_guard lock(r->mu);
        r->asked = "gpt";
        r->model = "model-a";
        r->stream = true;
        r->response_format = R"({"type":"json_object"})";
        r->input.add("in \"put\"\n", kMonitorChars);
        r->output.add("out", kMonitorChars);
        r->reasoning.add("why", kMonitorChars);
        r->calls.push_back({"call_1", "read", {}});
        r->calls.back().arguments.add("{\"path\":\"a\"}", kMonitorChars);
        r->tools = R"([{"name":"read"}])";
        r->usage = R"({"prompt_tokens":3})";
        r->error = "broken";
        r->http_status = 500;
        r->seed = ~0ull;
        r->has_seed = true;
        r->first_token_s = 0.12345;
    }
    finish(*r, 1002.75);
    std::string detail = "x";
    expect(!m.detail_json("nope", detail) && detail == "x", "no details for an unknown id");
    detail.clear();
    expect(m.detail_json(r->id, detail) && d.parse(detail), "the details are JSON: %s", detail.c_str());
    const json::Value& v = d.root();
    expect(keys(v) == head + ",input,input_truncated,output,output_truncated,reasoning,reasoning_truncated,response,"
                             "response_truncated,tools,tool_calls,tool_calls_truncated," + tail,
           "the members of the details: %s", keys(v).c_str());
    expect(v["asked"].as_string() == "gpt" && v["model"].as_string() == "model-a" && v["stream"].as_bool() &&
               v["response_format"]["type"].as_string() == "json_object" && v["input"].as_string() == "in \"put\"\n" &&
               v["output"].as_string() == "out" && v["reasoning"].as_string() == "why" &&
               v["tools"][0]["name"].as_string() == "read" && v["tool_calls"][0]["arguments"].as_string() == "{\"path\":\"a\"}" &&
               v["usage"]["prompt_tokens"].as_int64() == 3 && v["error"]["message"].as_string() == "broken" &&
               v["http_status"].as_int64() == 500 && v["wallclock_s"].as_double() == 2.5 &&
               v["first_token_s"].as_double() == 0.123 && v["seed"].integer_text() == "18446744073709551615",
           "the values of the details: %s", detail.c_str());
}

void listing() {
    Monitor m;
    std::vector<std::shared_ptr<MonitorRecord>> all;
    for (int i = 0; i < 130; ++i) {
        all.push_back(m.open("/p", i));
        if (i >= 5) finish(*all.back(), i + 0.5);   // the first five go on running
    }
    auto kept = m.snapshot();
    expect(kept.size() == kMonitorRecords && kept.front() == all.back(), "the newest 100 records, the newest first");
    bool running = true;
    for (int i = 0; i < 5; ++i) running &= std::find(kept.begin(), kept.end(), all[static_cast<size_t>(i)]) != kept.end();
    expect(running && kept[94] == all[35], "running records stay, the oldest finished ones go");
    expect(m.clear() == 5 && m.snapshot().size() == 5 && m.clear() == 5, "clear keeps the running records");
    for (int i = 0; i < 110; ++i) m.open("/q", i);
    expect(m.snapshot().size() == 115, "more than 100 running records are all listed");
}

void texts() {
    json::Document d;
    d.parse(R"({"model":"m","messages":[{"role":"user","content":"hé"}]})");
    expect(request_text(d.root()) == "{\n  \"model\": \"m\",\n  \"messages\": [\n    {\n      \"role\": \"user\",\n"
                                     "      \"content\": \"h\xC3\xA9\"\n    }\n  ]\n}",
           "a request's text: %s", request_text(d.root()).c_str());
    // a document points into its text, so the text needs a name
    const std::string two =
        R"([{"type":"function","function":{"name":"read","description":")" + std::string(600, 'd') +
        R"(","parameters":{"properties":{"path":{"type":"string","description":"p"},"n":{"type":["integer","null"]}},)"
        R"("required":["path"]}}},{"name":"flat"}])";
    d.parse(two);
    const std::string tools = tools_text(d.root());
    expect(tools == R"([{"name":"read","description":")" + std::string(500, 'd') +
                        R"(","params":[{"name":"path","type":"string","required":true,"description":"p"},)"
                        R"({"name":"n","type":null,"required":false,"description":""}]},)"
                        R"({"name":"flat","description":"","params":[]}])",
           "the tools' text: %s", tools.c_str());
    std::string many = "[";
    for (int i = 0; i < 200; ++i) many += std::string(i ? "," : "") + "{\"name\":\"t\"}";
    many += "]";
    d.parse(many);
    json::Document out;
    const std::string shortened = tools_text(d.root());
    expect(out.parse(shortened) && out.root().size() == kMonitorTools, "at most 128 tools");
    expect(tools_text(json::Value()) == "[]", "no tools");
}

// A writer, a reader and a cleaner at once: every answer is whole JSON.
void threads() {
    Monitor m;
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        for (int i = 0; i < 3000; ++i) {
            auto r = m.open("/v1/chat/completions", i);
            {
                std::lock_guard lock(r->mu);
                r->state = "generating";
                r->output.add("text ", kMonitorChars);
            }
            finish(*r, i + 1);
        }
        stop = true;
    });
    bool whole = true;
    int reads = 0;
    while (!stop) {
        json::Document d;
        const std::string list = m.list_json();
        whole &= d.parse(list);
        if (const json::Value& id = d.root()["requests"][0]["id"]; id.is_string()) {
            std::string detail;
            if (m.detail_json(id.as_string(), detail)) whole &= json::Document().parse(detail);
        }
        if (++reads % 50 == 0) m.clear();
    }
    writer.join();
    expect(whole && reads > 0, "reading while requests come and go (%d reads)", reads);
}

void totals() {
    Metrics m(1000.9);
    json::Document d;
    const std::string empty = m.json({});
    expect(d.parse(empty) && keys(d.root()) == "requests,totals,models" && d.root()["models"].size() == 0,
           "no request yet, no model loaded: %s", empty.c_str());
    for (int i = 0; i < 14; ++i) {
        FinishedRequest r;
        r.id = "r" + std::to_string(i);
        r.path = "/v1/chat/completions";
        r.finish = "stop";
        r.model = i % 2 ? "model-b" : "model-a";
        r.slot = i ? 1 : -1;
        r.time = 100 + i;
        r.duration_s = 1.23456;
        r.prompt_tokens = 100;
        r.reused = 40;
        r.output_tokens = i;
        r.prompt_ms = 10.06;
        r.decode_ms = 20;
        if (i == 13) r.decode_tok_s = 123.45, r.ttft_s = 0.5, r.drafts_offered = 7, r.drafts_accepted = 3, r.draft_len = 1.005;
        m.add(r);
    }
    FinishedRequest unknown;
    unknown.finish = "error";
    m.add(unknown);
    const std::string s = m.json(R"({"queued":2})");
    expect(d.parse(s), "the metrics are JSON");
    const json::Value& v = d.root();
    expect(keys(v) == "requests,totals,models,engine" && v["engine"]["queued"].as_int64() == 2, "the engine's part: %s",
           keys(v).c_str());
    expect(v["requests"].size() == 12 && v["requests"][1]["id"].as_string() == "r13", "the last 12 requests");
    const json::Value& r = v["requests"][1];
    expect(keys(r) == "id,path,model,slot,time,duration_s,finish,prompt_tokens,reused,output_tokens,prompt_ms,decode_tok_s,"
                      "hit_rate,pcie_share,ssd_share,drafts_offered,drafts_accepted,ttft_s,draft_len",
           "the members of a request: %s", keys(r).c_str());
    expect(r["model"].as_string() == "model-b" && r["slot"].as_int64() == 1 && r["duration_s"].as_double() == 1.235 &&
               r["prompt_ms"].as_double() == 10.1 && r["ttft_s"].as_double() == 0.5,
           "the values of a request");
    expect(v["requests"][2]["decode_tok_s"].is_null() && v["requests"][2]["ttft_s"].is_null() &&
               v["requests"][0]["slot"].is_null() && v["requests"][0]["model"].is_null(),
           "what is not known is null");
    const json::Value& t = v["totals"];
    expect(keys(t) == "since,requests,prompt,reused,written,prompt_ms,decode_ms,cost_input_per_million,"
                      "cost_output_per_million,cost_cache_write_per_million,cost_cache_hit_per_million,cost_usd",
           "the members of the totals: %s", keys(t).c_str());
    expect(t["since"].as_int64() == 1000 && t["requests"].as_int64() == 15 && t["prompt"].as_int64() == 1400 &&
               t["reused"].as_int64() == 560 && t["written"].as_int64() == 91 && t["decode_ms"].as_double() == 280,
           "the totals over all models");
    const json::Value &a = v["models"]["model-a"], &b = v["models"]["model-b"];
    expect(v["models"].size() == 2 && keys(a) == "requests,prompt_tokens,cached_tokens,output_tokens" &&
               a["requests"].as_int64() == 7 && a["output_tokens"].as_int64() == 42 && b["output_tokens"].as_int64() == 49 &&
               b["prompt_tokens"].as_int64() == 700 && b["cached_tokens"].as_int64() == 280,
           "the totals of each model: %s", s.c_str());
}

// A front with the shape of a small mixture-of-experts model and three tokens.
class ShapeFront final : public Front {
public:
    ShapeFront() { facts_.route_layers = 2, facts_.route_experts = 300, facts_.route_top_k = 2; }
    const Facts& facts() const override { return facts_; }
    Result<std::unique_ptr<Prompt>> chat(std::string_view, const RenderOptions&) const override { return fail("no"); }
    Result<std::unique_ptr<Prompt>> prompt(std::string_view, bool) const override { return fail("no"); }
    Result<std::unique_ptr<Prompt>> prompt(std::span<const int32_t>) const override { return fail("no"); }
    std::unique_ptr<Parser> parser(const Prompt&) const override { return nullptr; }
    void encode(std::string_view, bool, std::vector<int32_t>&) const override {}
    std::string_view token_bytes(int32_t id) const override {
        static constexpr std::string_view kTokens[] = {"a\"", "\xC3\xBC", "\xE2\x82"};
        return id >= 0 && id < 3 ? kTokens[id] : std::string_view();
    }
    bool special(int32_t) const override { return false; }

private:
    Facts facts_;
};

void experts() {
    const ShapeFront front;
    std::vector<Route> records;
    for (int32_t i = 0; i < 3; ++i) records.push_back({static_cast<uint64_t>(5 + i), 9, 1, i, {0, 299, 7, 8}});
    json::Document d;
    std::string s;
    routes_json(s, &front, "model-a", records, 4, 7);
    expect(d.parse(s), "the experts are JSON: %s", s.c_str());
    const json::Value& v = d.root();
    expect(keys(v) == "model,layers,experts,top_k,next,dropped,tokens" && v["layers"].as_int64() == 2 &&
               v["experts"].as_int64() == 300 && v["top_k"].as_int64() == 2 && v["next"].as_int64() == 7 &&
               !v["dropped"].as_bool() && v["model"].as_string() == "model-a",
           "the shape comes from the model: %s", s.c_str());
    const json::Value& t = v["tokens"][0];
    expect(v["tokens"].size() == 3 && keys(t) == "seq,request,slot,id,text,experts" && t["seq"].as_int64() == 5 &&
               t["experts"].size() == 4 && t["experts"][1].as_int64() == 299 && t["text"].as_string() == "a\"" &&
               v["tokens"][2]["text"].as_string() == "\xEF\xBF\xBD",
           "a token, and one that is part of a character: %s", s.c_str());
    const auto dropped = [&](std::span<const Route> r, uint64_t since, uint64_t next) {
        std::string text;
        routes_json(text, &front, "m", r, since, next);
        return text.find("\"dropped\":true") != text.npos;
    };
    expect(!dropped(records, 0, 7) && !dropped({}, 7, 7), "nothing is lost at the start and while nothing happens");
    expect(dropped(records, 3, 7) && dropped(records, 900, 7) && dropped({}, 900, 0), "a gap and another engine are told");
    s.clear();
    routes_json(s, nullptr, "m", records, 0, 0);
    expect(s == R"({"model":null,"layers":0,"experts":0,"top_k":0,"next":0,"dropped":false,"tokens":[]})",
           "no model is loaded: %s", s.c_str());
}

void tool_order() {
    api::ToolOrder order;
    const auto arrange = [&](const std::vector<std::string_view>& names) {
        std::string s;
        for (const size_t i : order.arrange(names)) s += (s.empty() ? "" : ",") + std::string(names[i]);
        return s;
    };
    expect(arrange({"alpha", "beta", "gamma"}) == "alpha,beta,gamma", "tools: first as sent");
    expect(arrange({"gamma", "alpha", "beta"}) == "alpha,beta,gamma", "tools: shuffled ones get the remembered order");
    expect(arrange({"delta", "beta", "alpha"}) == "alpha,beta,delta", "tools: known names in their order, then new ones");
    expect(arrange({"x", "y"}) == "x,y" && arrange({"y", "x"}) == "x,y", "tools: an unknown set as sent, then remembered");
    expect(arrange({"p", "q", "y"}) == "p,q,y", "tools: less than half in common: as sent");
    expect(arrange({"y", "x", "x"}) == "y,x,x", "tools: a name twice: as sent");
    expect(arrange({"y"}) == "y" && arrange({}).empty(), "tools: one or none");
    std::vector<std::string> names;
    for (size_t i = 0; i < 2 * api::ToolOrder::kRemembered; ++i) names.push_back("n" + std::to_string(i));
    for (size_t i = 0; i < names.size(); i += 2) arrange({names[i], names[i + 1]});
    expect(arrange({"gamma", "alpha", "beta"}) == "gamma,alpha,beta", "tools: 64 other orders later the first is forgotten");
}

}  // namespace

void monitor_tests() {
    limited_text();
    record_json();
    listing();
    texts();
    threads();
    totals();
    experts();
    tool_order();
}

}  // namespace nibbler::watch::test
