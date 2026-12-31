// fake_tests.cpp - the full fake kernel through its kernel file: every ability on and off, every command of its script
// language, many requests at once, cancelling, opening again and again. Then the same once more while the other fake
// kernel works in the same process.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <thread>

#include "tests/fake/support.h"

using namespace fake_test;

namespace {

constexpr std::string_view kTools =
    R"(,"tools":[{"type":"function","function":{"name":"get_weather","description":"the Wetter für heute","parameters":{"type":"object"}}},)"
    R"({"type":"function","function":{"name":"add"}}])";
std::string tools(std::string_view choice) { return std::string(kTools) + ",\"tool_choice\":" + std::string(choice); }

constexpr std::string_view kAll[] = {"ends_thinking", "grammar", "logprobs", "one_call", "routes", "trim", "pictures", "videos",
                                     "tools"};

std::vector<bool> flags(const Abilities& a) {
    return {a.ends_thinking, a.grammar, a.logprobs, a.one_call, a.routes, a.trim, a.pictures, a.videos, a.tools};
}

void the_descriptor() {
    Loaded full("fake_full", {}, false), small("fake", {}, false);
    bool kinds[6] = {}, changes = false;
    for (const Option& o : full.kernel->options()) kinds[static_cast<int>(o.kind)] = true, changes |= o.changes_output;
    check(full.kernel->name() == "fake-full" && full.kernel->gpu().empty() && full.kernel->start_gpu() && !full.kernel->memory() && std::ranges::count(kinds, true) == 6 && changes,
          "the descriptor: the name, and options of every kind");
    refused(full.kernel->probe(small.folder), "'nibbler-fake', not a 'nibbler-fake-full'");
    refused(small.kernel->probe(full.folder), "'nibbler-fake-full', not a 'nibbler-fake'");
    refused(full.kernel->probe(FAKE_MODELS), "config.json");
    check(must(full.kernel->probe(full.folder)).id == "fake-full", "each knows its own folder");

    const Facts a = must(full.kernel->front(full.start))->facts();
    const auto keep = must(small.kernel->front(small.start));
    const Facts& b = keep->facts();
    check(a.vocab % 32 != 0 && a.vocab != b.vocab && a.end_ids[0] != b.end_ids[0] && a.think_close != b.think_close,
          std::format("the vocabularies differ: {} and {} tokens", a.vocab, b.vocab));
}

void plans() {
    const auto plan = [](const Settings& s, uint64_t pool = 0) {
        Loaded m("fake_full", s, false, {}, pool);
        return m.kernel->plan(m.start);
    };
    const Need n = must(plan({{"context", "1000"}, {"slots", "3"}, {"memory-mib", "5"}, {"load-ms", "1500"}}));
    check(n.context == 1000 && n.slots == 3 && n.device_fixed == 5 << 20 && n.pool_min == 4000 && n.pool_want == 64000 &&
              n.pool_per_token == 4 && n.load_seconds == 1.5 && std::ranges::count(flags(n.abilities), true) == std::ssize(kAll),
          "a plan with everything on");
    json::Document doc;
    check(doc.parse(n.detail) && doc.root()["weights"].as_int64() == 5 << 20, "its details are JSON");
    bool one_off = true;
    for (size_t i = 0; i < std::size(kAll); ++i) {
        const auto f = flags(must(plan({{"without", std::string(kAll[i])}})).abilities);
        one_off &= !f[i] && std::ranges::count(f, true) == std::ssize(kAll) - 1;
    }
    const auto two = flags(must(plan({{"without", "grammar,trim"}})).abilities);
    const auto none = flags(must(plan({{"without", "all"}})).abilities);
    check(one_off && !two[1] && !two[5] && std::ranges::count(two, true) == std::ssize(kAll) - 2 && std::ranges::count(none, true) == 0,
          "abilities switched off: each alone, two, all");
    refused(plan({{"without", "grammar,flying"}}), "'flying'");
    refused(plan({{"context", "16385"}}), "context is 16385");
    refused(plan({{"slots", "0"}}), "slots is 0");
    refused(plan({{"round-ms", "-1"}}), "round-ms");
    refused(plan({{"system-file", "not/there"}}), "not/there");
    refused(plan({}, 100), "100");
}

void the_front(const std::filesystem::path& scratch) {
    const auto file = scratch / std::u8string_view(u8"süß.txt");
    std::ofstream(file, std::ios::binary) << "Be kind.";
    const std::u8string name = file.u8string();
    Loaded m("fake_full", {{"system-file", std::string(name.begin(), name.end())}});
    const Facts& f = m.front->facts();
    const std::string text = "Grüße, \"world\" 😀 and\n  [user] the 123 {\"a\":1}";
    check(m.text(m.ids(text, false)) == text && m.text(m.ids(text)) == text, "text to tokens and back");
    const auto with = m.ids("a[user]b"), plain = m.ids("a[user]b", false);
    check(with.size() == 3 && m.front->special(with[1]) && std::ranges::none_of(plain, [&](int32_t t) { return m.front->special(t); }),
          "control tokens in a text: read as such only on request");
    check(m.front->special(0) && !m.front->special(f.vocab - 1) && m.front->token_bytes(f.vocab).empty() &&
              m.front->token_bytes(-1).empty() && f.end_ids.size() == 2 && f.wrap_up.back() == f.think_close,
          "the facts");
    check(m.text(m.ids("\xFFz", false)) == "\xEF\xBF\xBDz", "broken UTF-8");

    const auto p = must(m.front->chat(
        R"({"messages":[{"role":"system","content":"S"},{"role":"user","content":[{"type":"text","text":"A"},{"type":"text","text":"B"}]},
        {"role":"assistant","content":null,"reasoning_content":"T","tool_calls":[{"id":"1","type":"function","function":{"name":"add","arguments":"{\"x\": 1}"}}]},
        {"role":"tool","tool_call_id":"1","content":"!say R"}],"unknown":1,"reasoning_effort":"medium")" +
            std::string(kTools) + "}",
        {.want_text = true}));
    check(p->text == "[system]Be kind.[end][system]\n{\"name\": \"get_weather\", \"description\": \"the Wetter für heute\", \"parameters\": "
                     "{\"type\": \"object\"}}\n{\"name\": \"add\"}[end][system]S[end][user]AB[end][assistant][think]T[/think][call]name=add"
                     "[args]{\"x\": 1}[/call][end][tool]!say R[end][assistant][think]" &&
              p->thinking && p->effort == "high" && m.text(p->ids) == p->text,
          "a prompt with everything, and --system-file: " + std::string(p->text));
    const auto shut = must(m.front->chat(user("x"), {.open_reply = false}));
    check(m.text(shut->ids) == "[system]Be kind.[end][user]x[end]" && shut->text.empty(), "a prompt that does not open the reply");

    for (const auto& [request, word] : std::initializer_list<std::pair<std::string, std::string_view>>{
             {"{", "not JSON"}, {"{}", "messages"}, {R"({"messages":[]})", "messages"},
             {R"({"messages":[{"role":"cat","content":"x"}]})", "'cat'"},
             {R"({"messages":[{"role":"user","content":[{"type":"smell"}]}]})", "'smell'"},
             {R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"media:0"}}]}]})", "not there"},
             {user("x", ",\"tool_choice\":\"required\""), "no tools"}, {user("x", ",\"tools\":[{}]"), "tools[0]"},
             {user("x", tools(R"({"type":"function","function":{"name":"fly"}})")), "'fly'"},
             {user("!dance"), "'!dance'"}, {user("!repeat x"), "!repeat"}, {user("!slow"), "!slow"}, {user("!call"), "!call"}})
        refused(m.front->chat(request, {}), word);

    check(m.front->special(must(m.front->prompt("[user]x", true))->ids[0]) && !m.front->special(must(m.front->prompt("[user]x", false))->ids[0]),
          "a prompt that is a text");
    const auto t = must(m.front->prompt("!say hi", true));
    refused(m.front->prompt("", true), "empty");
    refused(m.front->prompt(std::vector<int32_t>{f.vocab}), "outside");
    TestSink sink;
    must(m.engine->submit({.prompt = t.get(), .max_tokens = 99}, &sink));
    sink.wait_done();
    check(read(*m.front, *t, sink.ids).content == "hi", "commands work in it too");
}

void commands(Loaded& m) {
    const auto says = [&](std::string_view script, std::string_view want, std::string_view more = {}) {
        const auto a = ask(m, user(script, more));
        check(a->content == want && a->ended && a->wrong.empty() && a->sink.finish.reason == FinishReason::stop,
              std::format("{} -> {}", script.substr(0, 40), a->content.substr(0, 60)));
    };
    const std::string text = "Grüße, \"world\" \\ 😀 and\nthe rest! No commands";
    says(text, text);
    says("!say one\nsome words\n!say two\r\n!repeat , 3\n!say end", "one\ntwo,,,end");
    says("! this is none\n!!! neither", "! this is none\n!!! neither");
    says("!raw a[user]b[/call]", "a[user]b[/call]");
    says("!raw one[stop]two", "one");
    says("!junk", "]~[user]~[");
    says("!repeat [user] 2", "[user][user]");
    says("!describe", "I see no pictures.");
    says("!prompt", "[user]!prompt[end][assistant]");
    says("!think ignored\n!say without thinking", "without thinking");

    const auto a = ask(m, user("!request", ",\"temperature\":1.5"), [](Request& r) {
        r.max_tokens = 3000, r.sampling = {.temperature = 0.7f, .top_k = 5, .seed = 18446744073709551615ull}, r.cache_salt = "s\"";
        r.watched = false;
    });
    json::Document doc;
    check(doc.parse(a->content), a->content);
    const json::Value& v = doc.root();
    check(v["max_tokens"].as_int64() == 3000 && v["temperature"].as_double() == 0.7 && v["top_k"].as_int64() == 5 &&
              v["seed"].integer_text() == "18446744073709551615" && v["cache_salt"].as_string() == "s\"" &&
              !v["watched"].as_bool() && v["cache"].as_bool() && v["grammar"].as_string() == "none",
          "!request tells the fields the engine got");

    const auto start = std::chrono::steady_clock::now();
    const auto slow = ask(m, user("!slow 40\n!say abcdefgh"));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    check(slow->content == "abcdefgh" && ms >= 40, std::format("!slow: {:.0f} ms", ms));

    const auto failed = ask(m, user("!say ab\n!fail"));
    check(failed->content == "ab" && failed->sink.finish.reason == FinishReason::failed && failed->sink.error.find("fail") != std::string::npos,
          "!fail: " + failed->sink.error);
    check(ask(m, user("next"))->content == "next" && !m.engine->status().failed, "the engine goes on after it");
}

void thinking(Loaded& m) {
    const auto low = ask(m, user("hello", R"(,"reasoning_effort":"low")"));
    const auto high = ask(m, user("hello", R"(,"reasoning_effort":"high")"));
    const auto none = ask(m, user("hello", R"(,"reasoning_effort":"none")"));
    check(low->content == "hello" && !low->thinking.empty() && high->content == "hello" &&
              high->thinking.size() > low->thinking.size() && none->thinking.empty() && !none->prompt->thinking &&
              low->prompt->effort == "low" && high->prompt->effort == "high" && none->prompt->effort == "none",
          "the efforts none, low and high");
    constexpr std::string_view kLow = R"(,"reasoning_effort":"low")";
    const auto a = ask(m, user("!think I would [call]name=add[args]{}[/call] now\n!say done", kLow));
    check(a->thinking == "I would [call]name=add[args]{}[/call] now" && a->content == "done" && a->calls.empty(),
          "a call in the thinking is only a thought");

    const Facts& f = m.front->facts();
    const std::string wrap = m.text(f.wrap_up.first(f.wrap_up.size() - 1));
    const auto count = [&](const Answer& x) { return std::ranges::find(x.ids, f.think_close) - x.ids.begin() + 1; };
    const auto limited = ask(m, user("!think-long 500\n!say done", kLow), [](Request& r) { r.think_budget = 50, r.think_loop = 9; });
    check(limited->content == "done" && limited->thinking.ends_with(wrap) &&
              count(*limited) == 50 + static_cast<int64_t>(f.wrap_up.size()),
          std::format("a budget of 50 ends it after {} tokens", count(*limited)));
    const auto tight = ask(m, user("!think-long 500\n!say done", kLow), [&](Request& r) {
        r.think_budget = 5, r.max_tokens = 5 + static_cast<int32_t>(f.wrap_up.size());
    });
    check(!tight->thinking.ends_with(wrap) && count(*tight) == 6, "without room for the words only the closing token");
    const auto looping = ask(m, user("!think-repeat ha 500\n!say done", kLow), [](Request& r) { r.think_loop = 20; });
    check(looping->content == "done" && !looping->thinking.ends_with(wrap) && count(*looping) == 21,
          "a loop is noticed after 20 equal tokens");
    const auto free = ask(m, user("!think-long 500\n!say done", kLow));
    check(count(*free) == 501 && free->content == "done", "without a limit it thinks to its end");
}

void calls(Loaded& m) {
    const auto two = ask(m, user("Weather?\n!say I look.\n!call get_weather {\"city\": \"Köln\", \"n\": 2}\n!call add", kTools));
    check(two->content == "I look." && two->calls.size() == 2 && two->calls[0].name == "get_weather" && two->calls[0].complete &&
              two->calls[0].arguments == "{\"city\": \"Köln\", \"n\": 2}" && two->calls[1].name == "add" && two->calls[1].arguments == "{}" &&
              two->calls[0].raw == "[call]name=get_weather[args]{\"city\": \"Köln\", \"n\": 2}[/call]" && two->wrong.empty(),
          "text and two calls");
    const auto cut = ask(m, user("!call add {\"x\": 12345}", kTools), [](Request& r) { r.max_tokens = 12; });
    check(cut->sink.finish.reason == FinishReason::length && cut->calls.size() == 1 && !cut->calls[0].complete &&
              cut->calls[0].arguments.starts_with("{\"x\""),
          "a call that is cut off");
    const auto odd = ask(m, user("!raw [call]add[/call][call][/call][call]name=a[args]{[call]name=b[args]{}[/call][call]nam", kTools));
    check(odd->calls.size() == 3 && odd->calls[0].name == "add" && odd->calls[0].arguments == "{}" && odd->calls[1].name == "a" &&
              !odd->calls[1].complete && odd->calls[2].name == "b" && odd->calls[2].complete && odd->content == "[call][/call][call]nam",
          "broken calls: " + odd->content);
    const auto one = ask(m, user("!call add\n!call add", kTools), [](Request& r) { r.one_call = true; });
    check(one->calls.size() == 1 && one->calls[0].complete && one->sink.finish.reason == FinishReason::stop && !one->ended,
          "a stop after one call");

    const std::string script = "!say no\n!call add {\"x\": 1}";
    for (const std::string_view effort : {"none", "low"}) {
        const std::string more = std::format(",\"reasoning_effort\":\"{}\"", effort);
        const bool thinks = effort != "none";
        const auto named = ask(m, user(script, tools(R"({"type":"function","function":{"name":"get_weather"}})") + more));
        check(named->calls.size() == 1 && named->calls[0].name == "get_weather" && named->calls[0].arguments == "{\"x\": 1}" &&
                  named->content.empty() && named->prompt->after_thinking.empty() == !thinks && named->wrong.empty() &&
                  named->shown.ends_with(thinks ? "[think]" : "[call]name=get_weather[args]") && named->thinking.empty() == !thinks,
              std::format("a named call, effort {}: the prompt ends with {}", effort, named->shown.substr(named->shown.rfind("[assistant]"))));
        const auto any = ask(m, user(script, tools("\"required\"") + more));
        check(any->calls.size() == 1 && any->calls[0].name == "add" && any->content.empty() &&
                  any->shown.ends_with(thinks ? "[think]" : "[call]name="),
              "a required call to a tool of the model's choice");
        const auto unwilling = ask(m, user("hello", tools("\"required\"") + more));
        check(unwilling->calls.size() == 1 && unwilling->calls[0].name == "get_weather" && unwilling->calls[0].arguments == "{}",
              "a required call the message does not mention");
        const auto open = must(m.front->chat(user(script, tools("\"required\"") + more), {.grammar_writes_calls = true}));
        check(open->after_thinking.empty() && m.text(open->ids).ends_with(thinks ? "[think]" : "[assistant]"),
              "with grammar_writes_calls nobody opens it");
    }
    const auto hidden = must(m.front->chat(user("x", tools("\"none\"")), {}));
    check(m.text(hidden->ids).find("get_weather") == std::string::npos, "tool_choice none hides the tools");
}

// The server's own way for what an engine lacks: a second request that continues the reply with `more`.
void continued(Loaded& m) {
    const Facts& f = m.front->facts();
    const auto go_on = [&](std::string_view json, std::vector<int32_t> more) {
        const auto a = ask(m, json, [&](Request& r) { r.more = more; });
        more.insert(more.end(), a->sink.ids.begin(), a->sink.ids.end());
        return read(*m.front, *a->prompt, more);
    };
    const std::vector<int32_t> first = m.ids("on and on");
    std::vector<int32_t> more = first;
    more.insert(more.end(), f.wrap_up.begin(), f.wrap_up.end());
    const Reply r = go_on(user("!think-long 900\n!say after", R"(,"reasoning_effort":"low")"), more);
    check(r.content == "after" && r.thinking == m.text(more).substr(0, r.thinking.size()), "a reply continued after its thinking was cut");

    const std::string forced = user("!call add {\"x\": 1}", tools("\"required\"") + R"(,"reasoning_effort":"low")");
    const auto prompt = must(m.front->chat(forced, {}));
    more = {f.think_close};
    more.insert(more.end(), prompt->after_thinking.begin(), prompt->after_thinking.end());
    const Reply c = go_on(forced, more);
    check(c.calls.size() == 1 && c.calls[0].name == "add" && c.calls[0].arguments == "{\"x\": 1}", "a forced call opened by the server");

    const Reply half = go_on(user("abc def ghi"), m.ids("abc def"));
    check(half.content == "abc def ghi", "a reply continued in the middle");
}

void grammars(Loaded& m) {
    const Facts& f = m.front->facts();
    const auto city = [&](std::vector<Part> before, std::vector<Part> after) {
        std::vector<Part> p = std::move(before);
        p.insert(p.end(), {one_of({"{\"city\":", "{\"town\":"}), one_of({" \"", "\""}), {Part::Kind::string, {}}, one_of({"}"})});
        p.insert(p.end(), after.begin(), after.end());
        return p;
    };
    const auto run = [&](std::string_view json, std::shared_ptr<TestGrammar> g, GrammarStart start, const RenderOptions& o = {}, bool one = false) {
        auto a = ask(m, json, [&](Request& r) { r.grammar = g, r.grammar_start = start, r.grammar_trigger = f.calls.open, r.one_call = one; }, o);
        check(g->rolled_back > 0 && g->deepest == 2 && g->wrong == 0 && g->fills >= g->accepts - g->rolled_back,
              std::format("the grammar: {} masks, {} tokens accepted, {} of them taken back", g->fills.load(), g->accepts.load(),
                          g->rolled_back.load()));
        return a;
    };
    const auto grammar = [&](std::vector<Part> p, int32_t cap = 1 << 20) { return std::make_shared<TestGrammar>(*m.front, std::move(p), cap); };

    for (const int32_t cap : {1 << 20, 0}) {   // as lists where they fit, and always as bits
        const auto fits = run(user("!say {\"city\": \"Bonn am Rhein\"}"), grammar(city({}, {token(f.end_ids[0])}), cap), GrammarStart::reply);
        check(fits->content == "{\"city\": \"Bonn am Rhein\"}" && fits->ended, "a reply that fits: " + fits->content);
        const auto junk = run(user("!junk\n!say more"), grammar(city({}, {token(f.end_ids[0])}), cap), GrammarStart::reply);
        check(junk->content == "{\"city\":\"\"}" && junk->ended && junk->sink.finish.reason == FinishReason::stop,
              "one that does not: " + junk->content);
    }
    const auto half = run(user("!say {\"town\": 12}"), grammar(city({}, {token(f.end_ids[0])})), GrammarStart::reply);
    check(half->content == "{\"town\": \"\"}", "one that leaves it on the way: " + half->content);
    const auto endless = run(user("no"), grammar({{Part::Kind::many, {"a"}}, one_of({"b"}), token(f.end_ids[0])}), GrammarStart::reply);
    check(endless->content == "aaaaaaaab", "a pattern that could go on for ever: " + endless->content);
    const auto open_end = run(user("!junk"), grammar(city({}, {})), GrammarStart::reply);
    check(open_end->content == "{\"city\":\"\"}" && open_end->sink.finish.reason == FinishReason::stop, "a grammar without an end token");

    constexpr std::string_view kLow = R"(,"reasoning_effort":"low")";
    const auto later = run(user("!think free ~\n!junk", kLow), grammar(city({}, {token(f.end_ids[0])})), GrammarStart::after_thinking);
    check(later->thinking == "free ~" && later->content == "{\"city\":\"\"}", "from the end of the thinking on");

    // the call's grammar as the server writes it from Facts::calls
    const CallFormat& c = f.calls;
    const auto inside = [&](std::vector<std::string> names) {
        std::vector<Part> p{one_of({std::string(c.before_name)}), one_of(std::move(names)), token(m.ids(c.after_name)[0])};
        return city(std::move(p), {token(c.close)});
    };
    const auto g = grammar(inside({"get_weather", "add"}));
    const auto t = run(user("!say hi\n!call add {\"city\":\"Ulm\"}\n!say and\n!call fly {\"x\": 1}\n!say bye", kTools), g, GrammarStart::trigger);
    check(t->content == "hiandbye" && t->calls.size() == 2 && t->calls[0].name == "add" && t->calls[0].arguments == "{\"city\":\"Ulm\"}" &&
              t->calls[1].name == "add" && t->calls[1].arguments == "{\"city\":\"\"}" && g->starts == 2,
          "from each call's opening to its end: " + m.text(t->ids));

    for (const std::string_view more : {std::string_view(), kLow}) {
        std::vector<Part> whole = inside({"get_weather"});
        whole.insert(whole.begin(), token(c.open));
        const auto forced = run(user("!say I will not", tools("\"required\"") + std::string(more)), grammar(whole),
                                more.empty() ? GrammarStart::reply : GrammarStart::after_thinking, {.grammar_writes_calls = true}, true);
        check(forced->calls.size() == 1 && forced->calls[0].name == "get_weather" && forced->calls[0].complete && forced->content.empty(),
              "a demanded call written by the grammar alone: " + m.text(forced->ids));
    }
    const auto after_opening = run(user("!say no", tools("\"required\"") + std::string(kLow)),
                                   grammar({one_of({"add"}), token(m.ids(c.after_name)[0]), one_of({"{}"}), token(c.close)}),
                                   GrammarStart::after_thinking);
    check(after_opening->calls.size() == 1 && after_opening->calls[0].name == "add", "behind Prompt::after_thinking");
}

void probabilities(Loaded& m) {
    const auto a = ask(m, user("some words"), [](Request& r) { r.top_logprobs = 3; });
    bool right = a->sink.infos.size() == a->ids.size();
    for (size_t i = 0; right && i < a->ids.size(); ++i) {
        const auto& x = a->sink.infos[i];
        right = x.top.size() == 3 && x.top[0].id == a->ids[i] && x.top[0].logprob == x.logprob && x.top[1].logprob < x.logprob &&
                x.top[2].logprob < x.top[1].logprob && x.top[1].id != x.top[2].id;
    }
    check(right, "probabilities for every token, with 3 alternatives");
    const auto none = ask(m, user("some words"), [](Request& r) { r.top_logprobs = 0; });
    check(none->sink.infos.size() == none->ids.size() && none->sink.infos[0].top.empty() && ask(m, user("x"))->sink.infos.empty(),
          "without alternatives, and none at all");
}

void expert_routes(Loaded& m) {
    const auto a = ask(m, user("a few words to write"));
    std::vector<Route> all, newest;
    const uint64_t last = m.engine->routes(0, 100, newest);
    const uint64_t since = last - a->ids.size();
    m.engine->routes(since, 1000, all);
    bool right = all.size() == a->ids.size() && newest.size() == std::min<size_t>(8, a->ids.size()) && newest.back().seq == last;
    for (size_t i = 0; right && i < all.size(); ++i) {
        const auto& e = all[i].experts;
        right = all[i].seq == since + i + 1 && all[i].token == a->ids[i] && e.size() == 4 && e[0] != e[1] && e[2] != e[3] &&
                std::ranges::all_of(e, [](uint16_t x) { return x < 8; });
    }
    check(right, std::format("the routes of {} tokens", all.size()));
    std::vector<Route> two, none;
    check(m.engine->routes(since, 2, two) == since + 2 && two.size() == 2 && m.engine->routes(last, 9, none) == last && none.empty(),
          "read in parts");
}

void conversations() {
    Loaded m("fake_full", {{"context", "2000"}}, true, {}, 8000 * 2);
    std::string words;
    for (int i = 0; i < 100; ++i) words += "word" + std::to_string(i * 7919 % 1000) + " ";
    const std::string long_one = user(words);
    const auto salted = [&](std::string_view salt, bool cache = true) {
        return ask(m, long_one, [=](Request& r) { r.cache_salt = salt, r.cache = cache, r.max_tokens = 5; });
    };
    const auto a = salted("a"), again = salted("a"), other = salted("b"), uncached = salted("a", false);
    const auto n = static_cast<int32_t>(a->prompt->ids.size());
    check(a->sink.finish.cached_tokens == 0 && again->sink.finish.cached_tokens == n - 1 && other->sink.finish.cached_tokens == 0 &&
              uncached->sink.finish.cached_tokens == 0 && again->sink.finish.prompt_tokens == n,
          std::format("a prompt of {} tokens: read again only with the same salt", n));
    const auto& p = a->sink.progress_calls;
    bool steps = p.size() == static_cast<size_t>(n + 63) / 64 + 1 && p.front().processed == 0 && p.back().processed == n;
    for (size_t i = 1; i < p.size(); ++i) steps &= p[i].processed > p[i - 1].processed && p[i].total == n && p[i].ms >= p[i - 1].ms;
    check(steps && again->sink.progress_calls.size() == 2 && again->sink.progress_calls[0].cached == n - 1,
          std::format("the progress: {} steps for the whole, one for the rest", p.size() - 1));
    Status s = m.engine->status();
    check(s.lookups == 3 && s.hits == 1 && s.tokens_reused == n - 1 && s.evictions == 0 && s.conversations == 2 && s.context == 2000,
          "the counters");

    // the next turn of a conversation begins with the last one's prompt and reply
    ask(m, user("hello"), [](Request& r) { r.cache_salt = "turn"; });
    const auto turn = ask(m, R"({"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hello"},{"role":"user","content":"more"}]})",
                          [](Request& r) { r.cache_salt = "turn"; });
    check(turn->sink.finish.cached_tokens == static_cast<int32_t>(m.ids("[user]hello[end][assistant]hello[end]").size()),
          std::format("the next turn finds {} tokens", turn->sink.finish.cached_tokens));

    const uint64_t some = m.engine->trim(400), all = m.engine->trim(1 << 30);
    s = m.engine->status();
    check(some == 400 && all > 1000 && s.conversations == 0 && s.evictions == 3 && m.engine->trim(100) == 0 &&
              salted("a")->sink.finish.cached_tokens == 0,
          std::format("trim gives back 400 bytes, then the other {}", all));
    for (int i = 0; i < 12; ++i) salted(std::to_string(i));
    s = m.engine->status();
    check(s.conversations * n * 4 <= 16000 + n * 4 && s.evictions > 3, std::format("a full cache lets the oldest go: {} are left", s.conversations));
}

void drafts(Loaded& m) {
    const std::string text = "The quick brown fox jumps over the lazy dog and is gone";
    const auto plain = ask(m, user("!say " + text));
    const auto same = ask(m, user("!say " + text, R"(,"prediction":{"type":"content","content":")" + text + "\"}"));
    const auto near = ask(m, user("!say " + text, R"(,"prediction":{"type":"content","content":[{"type":"text","text":"The quick brown cat jumps over the lazy dog and stays"}]})"));
    const Finish &p = plain->sink.finish, &q = same->sink.finish, &r = near->sink.finish;
    check(p.drafted > 0 && p.drafts_kept > 0 && p.drafts_kept < p.drafted && p.prediction_kept == 0,
          std::format("drafts: {} of {} kept", p.drafts_kept, p.drafted));
    check(q.prediction_kept >= q.drafts_kept - 1 && q.drafts_kept == q.drafted && q.prediction_kept > r.prediction_kept && r.prediction_kept > 10 &&
              r.drafts_kept < r.drafted && same->content == text && near->content == text,
          std::format("a right prediction: {} of {} kept, one that differs in places: {} of {}", q.prediction_kept, q.drafted,
                      r.prediction_kept, r.drafted));
    check(q.written == static_cast<int32_t>(same->ids.size()) && q.decoded == q.written && q.slot >= 0 && q.write_ms >= 0 && q.prompt_ms >= 0,
          "the finish");
}

void pictures(Loaded& m) {
    const TestMedia red(MediaKind::picture, 64, 48, 0, {0xFF0000}), blue(MediaKind::picture, 64, 48, 0, {0x0000FF}),
        busy(MediaKind::picture, 13, 20, 0, {0}),
        film(MediaKind::video, 32, 32, 2, {0x010203, 0, 0x101010, 0, 0xABCDEF});
    const std::string both = R"({"messages":[{"role":"user","content":[{"type":"text","text":"!describe"},)"
                             R"({"type":"image_url","image_url":{"url":"media:1"}},{"type":"video_url","video_url":{"url":"media:0"}}]}]})";
    const Media* const list[] = {&film, &red};
    const auto a = ask(m, both, {}, {.media = list});
    check(a->content == "1: picture 64x48 #ff0000\n2: video 32x32 #010203 #101010 #abcdef" &&
              a->shown.find("[picture][picture][picture][picture][video][video][video][end]") != std::string::npos,
          a->content);
    ask(m, both, {}, {.media = list});
    check(red.reads == 1 && film.reads == 1, "seen again, they are not decoded again");

    const std::string one = R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"media:0"}},{"type":"text","text":"!describe"}]}]})";
    const auto with = [&](const Media& x) {
        const Media* const only[] = {&x};
        return ask(m, one, {}, {.media = only});
    };
    const auto first = with(red), same = with(red), other = with(blue);
    check(same->sink.finish.cached_tokens == first->sink.finish.prompt_tokens - 1 && other->sink.finish.cached_tokens == 1 &&
              other->content.ends_with("#0000ff"),
          "the conversation cache tells two pictures of the same size apart");
    const Media* const full[] = {&busy};
    const auto p = must(m.front->chat(one, {.media = full}));
    refused(m.engine->prepare(*p, true), "full", Fault::busy);
    TestSink sink;
    refused(m.engine->submit({.prompt = p.get(), .max_tokens = 5}, &sink), "prepared", Fault::broken);
    refused(m.front->chat(one, {}), "not there");
}

void outlives(const std::filesystem::path& scratch) {
    const std::u8string u = (scratch / "store" / "deeper").u8string();
    const std::string store(u.begin(), u.end());
    for (int i = 1; i <= 3; ++i) {
        Loaded m("fake_full", {}, true, store);
        ask(m, user("one")), ask(m, user("two"));
        json::Document doc;
        const std::string extras = m.engine->extras();
        check(doc.parse(extras) && doc.root()["starts"].as_int64() == i && doc.root()["conversations_before"].as_int64() == (i > 1 ? 2 : 0) &&
                  doc.root()["abilities"].size() == std::size(kAll),
              extras);
    }
}

void options() {
    Loaded m("fake_full", {{"shout", "on"}, {"effort", "low"}, {"round-ms", "5"}, {"load-ms", "60"}}, false);
    auto front = must(m.kernel->front(m.start));
    m.start.front = front.get();
    const auto start = std::chrono::steady_clock::now();
    m.engine = must(m.kernel->open(m.start));
    check(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(55), "load-ms: loading takes its time");
    m.front = std::move(front);
    const auto a = ask(m, user("be loud, ü"));
    check(a->content == "BE LOUD, ü" && !a->thinking.empty() && a->prompt->effort == "low", "shout and effort: " + a->content);
    const auto calm = ask(m, user("x", R"(,"reasoning_effort":"none")"));
    check(calm->thinking.empty() && a->sink.finish.write_ms >= 5, "a request's own effort counts, and round-ms");
    Loaded broken("fake_full", {{"load-fail", "the disk is on fire"}}, false);
    const auto f = must(broken.kernel->front(broken.start));
    broken.start.front = f.get();
    refused(broken.kernel->open(broken.start), "the disk is on fire", Fault::broken);
}

void everything_off() {
    Loaded m("fake_full", {{"without", "all"}});
    const Facts& f = m.front->facts();
    constexpr std::string_view kLow = R"(,"reasoning_effort":"low")";
    refused(try_submit(m, user("x"), [](Request& r) { r.think_budget = 5; }), "limit", Fault::broken);
    refused(try_submit(m, user("x"), [](Request& r) { r.top_logprobs = 0; }), "probabilities", Fault::broken);
    refused(try_submit(m, user("x"), [](Request& r) { r.one_call = true; }), "one call", Fault::broken);
    refused(try_submit(m, user("x"), [&](Request& r) { r.grammar = std::make_shared<TestGrammar>(*m.front, std::vector<Part>{}); }),
            "grammar", Fault::broken);
    const TestMedia picture(MediaKind::picture, 4, 4, 0, {1}), film(MediaKind::video, 4, 4, 1, {1});
    const std::string look = R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"media:0"}}]}]})";
    for (const Media* x : {static_cast<const Media*>(&picture), static_cast<const Media*>(&film)}) {
        const Media* const list[] = {x};
        refused(m.front->chat(look, {.media = list}), "without");
    }
    const auto a = ask(m, user("!say hi\n!call add", std::string(kTools) + std::string(kLow)));
    std::vector<Route> none;
    check(a->content == "hi" && a->calls.size() == 1 && !a->thinking.empty() && m.engine->routes(0, 9, none) == 0 && none.empty() &&
              m.engine->trim(1 << 20) == 0 && m.engine->status().conversations == 1,
          "it chats, thinks and calls all the same; no routes, no trim");
    const auto forced = ask(m, user("!call add {\"x\": 1}", tools("\"required\"") + std::string(kLow)));
    const auto close = std::ranges::find(forced->ids, f.think_close);
    check(!forced->prompt->after_thinking.empty() && close != forced->ids.end() && *(close + 1) != f.calls.open,
          "the opening of a call after the thinking is left to the server");
    continued(m);
}

void at_once() {
    Loaded m("fake_full", {{"slots", "3"}});
    std::atomic<int> right = 0;
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i)
        threads.emplace_back([&, i] {
            for (int k = 0; k < 25; ++k) {
                const std::string text = std::format("thread {} asks for the {}th time, the same words each time", i, k);
                const auto a = ask(m, user(text, k % 2 ? R"(,"reasoning_effort":"low")" : ""), [&](Request& r) { r.top_logprobs = k % 3 - 1; });
                right += a->content == text && a->sink.dones == 1 && a->sink.finish.reason == FinishReason::stop;
            }
        });
    for (auto& t : threads) t.join();
    const Status s = m.engine->status();
    check(right == 200 && s.queued == 0 && s.slots.size() == 3 && std::ranges::all_of(s.slots, [](const Slot& x) { return x.state == SlotState::idle; }),
          std::format("8 threads with 25 requests each, 3 slots: {} replies are right", right.load()));
}

void cancelling() {
    Loaded m("fake_full", {{"slots", "1"}, {"round-ms", "2"}});
    const auto submit = [&](const Prompt& p, TestSink& sink) { return must(m.engine->submit({.prompt = &p, .max_tokens = 4000}, &sink)); };
    std::string words;
    for (int i = 0; i < 1500; ++i) words += "w ";
    const auto big = must(m.front->chat(user("!repeat x 4000\n" + words), {})), small = must(m.front->chat(user("hi"), {}));
    TestSink reading, writing, queued;
    const uint64_t a = submit(*big, reading), q = submit(*small, queued);
    check(reading.wait([&] { return reading.progress_calls.size() > 2; }), "a long prompt is read");
    Status s = m.engine->status();
    check(s.queued == 1 && s.slots[0].state == SlotState::reading && s.slots[0].request == a && s.slots[0].read > 0 &&
              s.slots[0].read < s.slots[0].prompt_tokens && s.slots[0].prompt_ms < 0,
          "the status while it is");
    m.engine->cancel(q);
    queued.wait_done();
    check(queued.finish.reason == FinishReason::cancelled && queued.finish.slot == -1 && queued.ids.empty() && reading.dones == 0,
          "cancelled in the queue");
    m.engine->cancel(a);
    reading.wait_done();
    check(reading.finish.reason == FinishReason::cancelled && reading.finish.slot == 0 && reading.ids.empty() && reading.finish.written == 0,
          "cancelled while its prompt is read");
    const uint64_t w = submit(*big, writing);
    check(writing.wait([&] { return writing.ids.size() > 9; }), "it writes");
    s = m.engine->status();
    check(s.slots[0].state == SlotState::writing && s.slots[0].written > 9 && s.slots[0].max_tokens == 4000 && s.slots[0].cached > 0 &&
              s.slots[0].first_token_s >= 0 && s.slots[0].tokens_per_s > 0 && s.slots[0].tokens_per_round >= 1 && s.slots[0].prompt_ms >= 0,
          "the status while it does, after what the cancelled one had read came from the cache");
    m.engine->cancel(w);
    writing.wait_done();
    check(writing.finish.reason == FinishReason::cancelled && writing.finish.written == static_cast<int32_t>(writing.ids.size()),
          "cancelled while it writes");
    m.engine->cancel(w), m.engine->cancel(0), m.engine->cancel(1ull << 60);
    check(ask(m, user("after"))->content == "after" && writing.dones == 1, "cancelling again, and what never was, does nothing");

    // at every moment: as soon as it is submitted, and after growing waits
    int ended = 0;
    for (int i = 0; i < 60; ++i) {
        TestSink sink;
        const uint64_t id = submit(i % 2 ? *big : *small, sink);
        if (i % 3) std::this_thread::sleep_for(std::chrono::microseconds(i * 150));
        m.engine->cancel(id);
        sink.wait_done();
        ended += sink.dones == 1 && (sink.finish.reason == FinishReason::cancelled || sink.finish.reason == FinishReason::stop);
    }
    check(ended == 60, "60 requests cancelled at any moment: each ends once");
}

void refusals_and_limits(Loaded& m) {
    std::string words;
    for (int i = 0; i < 9000; ++i) words += "w ";
    refused(try_submit(m, user(words), [](Request&) {}), "the context holds 8192");
    refused(try_submit(m, user("x"), [](Request& r) { r.max_tokens = 0; }), "max_tokens");
    const std::vector<int32_t> foreign{1 << 20};
    refused(try_submit(m, user("x"), [&](Request& r) { r.stop_ids = foreign; }), "outside");
    refused(try_submit(m, user("x"), [](Request& r) { r.top_logprobs = 21; }), "20");
    const auto length = ask(m, user("!repeat x 20000"), [](Request& r) { r.max_tokens = 100000; });
    check(length->sink.finish.reason == FinishReason::length && length->ids.size() + length->prompt->ids.size() == 8192, "a reply ends with the context");
    const auto five = ask(m, user("!repeat x 20"), [](Request& r) { r.max_tokens = 5; });
    check(five->sink.finish.reason == FinishReason::length && five->ids.size() == 5, "and with max_tokens");
    const std::vector<int32_t> stop = m.ids(",");
    const auto stopped = ask(m, user("one,two"), [&](Request& r) { r.stop_ids = stop; });
    check(stopped->content == "one," && stopped->sink.finish.reason == FinishReason::stop, "and with a stop id, which is delivered");
}

void hanging() {
    Loaded m("fake_full", {{"slots", "2"}});
    const auto bad = must(m.front->chat(user("!say so far\n!hang"), {})), good = must(m.front->chat(user("!slow 50\n!repeat x 4000"), {}));
    TestSink one, two, three;
    must(m.engine->submit({.prompt = good.get(), .max_tokens = 4000}, &two));
    must(m.engine->submit({.prompt = bad.get(), .max_tokens = 4000}, &one));
    must(m.engine->submit({.prompt = good.get(), .max_tokens = 4000}, &three));
    one.wait_done(), two.wait_done(), three.wait_done();
    check(read(*m.front, *bad, one.ids).content == "so far" && one.finish.reason == FinishReason::failed && two.finish.reason == FinishReason::failed &&
              three.finish.reason == FinishReason::failed && one.error.find("did not end") != std::string::npos && m.engine->status().failed,
          "a round that does not end fails every request: " + one.error);
    refused(try_submit(m, user("x"), [](Request&) {}), "stopped", Fault::broken);
    m.engine.reset();
    m.engine = must(m.kernel->open(m.start));
    check(ask(m, user("again"))->content == "again" && !m.engine->status().failed, "closed and opened again, it works");
}

void open_and_close() {
    Loaded m("fake_full");
    int right = 0;
    for (int i = 0; i < 50; ++i) {
        m.engine.reset();
        m.engine = must(m.kernel->open(m.start));
        if (i % 5 == 0) {   // the front and the file too
            Loaded other("fake_full");
            right += ask(other, user("other"))->content == "other";
        }
        right += ask(m, user("hi"))->content == "hi" && m.engine->status().lookups == 1;
    }
    check(right == 60, "opened and closed 50 times, a request each time");
}

void suite(const std::filesystem::path& scratch) {
    std::filesystem::remove_all(scratch);
    std::filesystem::create_directories(scratch);
    the_descriptor();
    plans();
    the_front(scratch);
    {
        Loaded m("fake_full");
        commands(m);
        thinking(m);
        calls(m);
        continued(m);
        grammars(m);
        probabilities(m);
        expert_routes(m);
        drafts(m);
        pictures(m);
        refusals_and_limits(m);
    }
    conversations();
    outlives(scratch);
    options();
    everything_off();
    at_once();
    cancelling();
    hanging();
    open_and_close();
    std::filesystem::remove_all(scratch);
}

// The other fake kernel at work until it is told to stop; every reply must be its own.
struct Neighbour {
    Loaded m{"fake"};
    std::atomic<bool> quit = false;
    int asked = 0, right = 0;
    std::thread thread{[this] {
        for (; !quit; ++asked) {
            const std::string text = "Hello world, for the time " + std::to_string(asked);
            right += ask(m, user(text, asked % 2 ? R"(,"reasoning_effort":"high")" : ""))->content == text;
        }
    }};
    ~Neighbour() {
        quit = true;
        thread.join();
        check(right == asked && asked > 0, std::format("the other kernel wrote {} replies meanwhile, {} right", asked, right));
    }
};

}  // namespace

int main() {
    const auto start = std::chrono::steady_clock::now();
    const auto scratch = std::filesystem::path(FAKE_KERNELS).parent_path() / "fake_tests.tmp";
    suite(scratch);
    std::printf("---- once more, with the other fake kernel at work in the same process\n");
    {
        Neighbour neighbour;
        suite(scratch);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (g_failed) std::printf("%d of %d checks FAILED (%.1f s)\n", g_failed.load(), g_checks.load(), s);
    else std::printf("all %d checks passed (%.1f s)\n", g_checks.load(), s);
    return g_failed ? 1 : 0;
}
