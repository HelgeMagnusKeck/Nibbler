// agents_tests.cpp - the agents view (server/watch/agents.h) on hand-made records: grouping (a conversation of several
// turns, a subagent, a title request that joins, a summary that continues, inputs that were cut), the states, the
// details and their wrapping, and the JSON of both answers.
#include <algorithm>

#include "sdk/text/utf8.h"
#include "server/base/base.h"
#include "server/watch/agents.h"
#include "tests/watch/check.h"

namespace nibbler::watch::test {

namespace {

std::string q(std::string_view s) {
    std::string out;
    json::dump(json::Value::string(s), out);
    return out;
}

// A record as the server opens it.
std::shared_ptr<MonitorRecord> add(Monitor& m, double at, std::string_view request) {
    auto r = m.open("/v1/chat/completions", at);
    json::Document d;
    if (!expect(d.parse(request), "agents: a test's request parses: %.80s", std::string(request).c_str())) return r;
    const std::string text = request_text(d.root());
    std::lock_guard lock(r->mu);
    r->input.add(text, kMonitorChars);
    if (d.root().find("tools")) r->tools = "[{\"name\": \"x\"}]";
    return r;
}

std::string chat(std::string_view sys, std::initializer_list<std::string_view> turns, bool tools) {
    std::string s = "{\"model\": \"m\", \"messages\": [{\"role\": \"system\", \"content\": " + q(sys) + "}";
    bool user = true;
    for (std::string_view t : turns) {
        s += ", {\"role\": \"" + std::string(user ? "user" : "assistant") + "\", \"content\": " + q(t) + "}";
        user = !user;
    }
    s += "]";
    if (tools) s += ", \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"read\", \"parameters\": {}}}]";
    return s + "}";
}

void rec_run(MonitorRecord& r) {
    std::lock_guard lock(r.mu);
    r.state = "generating";
    r.prompt_tokens = 1000;
}
void rec_think(MonitorRecord& r, std::string_view t) {
    std::lock_guard lock(r.mu);
    r.reasoning.add(t, kMonitorChars);
}
void rec_write(MonitorRecord& r, std::string_view t) {
    std::lock_guard lock(r.mu);
    r.output.add(t, kMonitorChars);
    r.output_tokens += 10;
}
void rec_call(MonitorRecord& r, std::string_view name, std::string_view args) {
    std::lock_guard lock(r.mu);
    r.calls.push_back({"call_" + std::to_string(r.calls.size()), std::string(name), {}});
    r.calls.back().arguments.add(args, kMonitorChars);
}
void rec_end(MonitorRecord& r, double at, bool error = false) {
    std::lock_guard lock(r.mu);
    r.state = error ? "error" : "completed";
    r.finished_at = at;
    if (error) r.error = "the engine failed";
    if (!r.prompt_tokens) r.prompt_tokens = 1000;
}

const AgentRow* find(const std::vector<AgentRow>& rows, std::string_view title) {
    for (const AgentRow& a : rows)
        if (a.title == title) return &a;
    return nullptr;
}

std::string kinds(const std::vector<DetailLine>& lines) {
    static const char* k = "TkacI";   // text, thinking, answer, call, info
    std::string s;
    for (const DetailLine& l : lines) s += k[l.kind];
    return s;
}

size_t columns(std::string_view s) {   // narrow characters and CJK only, as in the tests below
    size_t n = 0;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const size_t len = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        n += len == 3 && c >= 0xE4 && c <= 0xE9 ? 2 : 1;
        i += len;
    }
    return n;
}

const char* kSys = "You are a coding agent.\nWorking directory: C:\\proj\nUse the tools.";

void test_grouping() {
    Monitor m;
    // A conversation of three requests, a title request beside it, then its running third request.
    auto r1 = add(m, 100, chat(kSys, {"Fix the bug in foo.cpp"}, true));
    rec_run(*r1);
    rec_call(*r1, "read", R"({"filePath": "C:/proj/foo.cpp"})");
    rec_end(*r1, 105);
    auto r2 = add(m, 106, chat(kSys, {"Fix the bug in foo.cpp", "I read it.", "<system-reminder>x</system-reminder>go on"}, true));
    rec_run(*r2);
    rec_call(*r2, "edit", R"({"filePath": "C:/proj/foo.cpp", "oldString": "a", "newString": "b"})");
    rec_end(*r2, 108);
    auto tr = add(m, 108.5, chat("Generate a short title for the conversation.", {"Fix the bug in foo.cpp"}, false));
    rec_end(*tr, 109);
    double now = 120;
    std::vector<AgentRow> rows = list_agents(m, now);
    expect(rows.size() == 1, "agents: the title request joins the conversation (%zu rows)", rows.size());
    if (rows.empty()) return;
    const std::string key = rows[0].key;
    expect(rows[0].title == "Fix the bug in foo.cpp" && rows[0].kind == "main" && rows[0].requests == 3 &&
               rows[0].tools == 2 && rows[0].state == "tool" && !rows[0].active && rows[0].slot == -1,
           "agents: multi-turn row: %s %s %d requests %d tools %s", rows[0].title.c_str(), rows[0].kind.c_str(),
           rows[0].requests, rows[0].tools, rows[0].state.c_str());
    expect(rows[0].started_at == 100 && rows[0].last_at == 109, "agents: started %f last %f", rows[0].started_at,
           rows[0].last_at);
    expect(list_agents(m, 108 + 901)[0].state == "done", "agents: a tool call without a next request for 15 min: done");

    // The states of the third request as it goes.
    auto r3 = add(m, 110, chat(kSys, {"Fix the bug in foo.cpp", "Edited.", "Now run the tests"}, true));
    auto state = [&] {
        rows = list_agents(m, now);
        return rows.size() == 1 ? rows[0].state : "rows " + std::to_string(rows.size());
    };
    expect(state() == "waiting" && rows[0].active && rows[0].requests == 4, "agents: queued: %s", state().c_str());
    rec_run(*r3);
    {
        std::lock_guard lock(r3->mu);
        r3->slot = 3;
    }
    expect(state() == "reading" && rows[0].slot == 3 && rows[0].ctx_tokens == 1000, "agents: reading: %s slot %d ctx %d",
           state().c_str(), rows[0].slot, rows[0].ctx_tokens);
    rec_think(*r3, "The tests are in tests/. ");
    expect(state() == "thinking", "agents: thinking: %s", state().c_str());
    rec_write(*r3, "I will run them.");
    expect(state() == "writing" && rows[0].ctx_tokens == 1010, "agents: writing: %s ctx %d", state().c_str(),
           rows[0].ctx_tokens);
    rec_call(*r3, "bash", R"({"command": "ctest --output-on-fail)");
    expect(state() == "calling", "agents: calling: %s", state().c_str());
    expect(rows[0].key == key, "agents: the key stays");

    // A title request while the conversation's request runs: the row shows the conversation's request.
    auto t2 = add(m, 111, chat("Generate a short title for the conversation.", {"Fix the bug in foo.cpp"}, false));
    rec_run(*t2);
    rec_write(*t2, "Fix foo");
    expect(state() == "calling" && rows[0].requests == 5, "agents: a running title request does not hide the call: %s",
           state().c_str());
    rec_end(*t2, 111.5);

    // Details while the call streams: task, latest instruction, thinking, answer, the call's main argument.
    std::vector<DetailLine> d = agent_details(m, key, 0);
    std::string all;
    for (const DetailLine& l : d) all += std::to_string(l.kind) + ":" + l.s + "\n";
    expect(kinds(d) == "ITIITIkIaIc", "agents: details kinds %s\n%s", kinds(d).c_str(), all.c_str());
    expect(all.find("0:Fix the bug in foo.cpp\n") != std::string::npos &&
               all.find("4:project: C:\\proj\n") != std::string::npos &&
               all.find("0:Now run the tests\n") != std::string::npos &&
               all.find("3:bash  ctest --output-on-fail\n") != std::string::npos,
           "agents: details text\n%s", all.c_str());
    expect(agent_details(m, "nope", 40).empty(), "agents: unknown key: no details");

    rec_end(*r3, 130);
    now = 131;
    expect(state() == "tool" && rows[0].ctx_tokens == 1010, "agents: finished with a call: %s", state().c_str());
    // A compacted conversation: starts with a summary, same system prompt: continues the row.
    auto r4 = add(m, 200, chat(kSys, {"Context summary:\n## Goal\nFix the bug in foo.cpp and run the tests\n## Done\n..."}, true));
    rec_run(*r4);
    rec_write(*r4, "All tests pass.");
    rec_end(*r4, 205);
    now = 210;
    expect(state() == "done" && rows[0].requests == 6 && rows[0].key == key && rows[0].title == "Fix the bug in foo.cpp",
           "agents: the summary continues the conversation: %s %d requests %s", state().c_str(), rows[0].requests,
           rows[0].title.c_str());
    // With another system prompt it is a conversation of its own, titled by the summary's goal.
    auto r5 = add(m, 220, chat("Another agent.", {"Context summary:\n## Goal\nWrite the docs\n## Done\n..."}, true));
    rec_end(*r5, 221);
    rows = list_agents(m, 230);
    expect(rows.size() == 2 && rows[0].title == "Write the docs" && rows[1].key == key,
           "agents: another system prompt: own row, newest first (%zu rows, %s)", rows.size(),
           rows.empty() ? "" : rows[0].title.c_str());
    // The window: only conversations active in the last N seconds.
    expect(list_agents(m, 230, 15).size() == 1 && list_agents(m, 230, 15, 0).empty(), "agents: window and max_rows");
}

void test_kinds() {
    Monitor m;
    auto a = add(m, 10, chat(kSys, {"Port the server"}, true));
    rec_run(*a);
    auto e = add(m, 11, chat("You are a file search specialist. Find files.", {"Find all callers of bar()"}, true));
    rec_run(*e);
    rec_write(*e, "Found 3.");
    rec_end(*e, 12);
    auto s = add(m, 13, chat(kSys, {"You are a subagent spawned by another session.\n\nReview the diff in src/"}, true));
    rec_end(*s, 14);
    auto c = add(m, 15, chat("You help.", {"<user_input mode=\"act\">Rename **foo** to bar</user_input>"}, true));
    rec_end(*c, 16, true);
    std::vector<AgentRow> rows = list_agents(m, 20);
    const AgentRow* main = find(rows, "Port the server");
    const AgentRow* ex = find(rows, "Find all callers of bar()");
    const AgentRow* sub = find(rows, "Review the diff in src/");
    const AgentRow* err = find(rows, "Rename foo to bar");
    expect(rows.size() == 4 && main && ex && sub && err, "agents: four conversations (%zu)", rows.size());
    if (!(main && ex && sub && err)) {
        for (const AgentRow& r : rows) std::printf("    row %s | %s | %s\n", r.title.c_str(), r.kind.c_str(), r.state.c_str());
        return;
    }
    expect(main->kind == "main" && ex->kind == "subagent" && sub->kind == "subagent", "agents: kinds %s %s %s",
           main->kind.c_str(), ex->kind.c_str(), sub->kind.c_str());
    expect(rows[0].title == "Port the server" && rows[0].active && rows[0].state == "reading",
           "agents: the working agent first");
    expect(err->state == "error" && !err->active, "agents: a request that ended in an error: %s", err->state.c_str());
    std::vector<DetailLine> d = agent_details(m, err->key, 40);
    bool has_error = false;
    for (size_t i = 0; i + 1 < d.size(); ++i)
        has_error |= d[i].s == "error" && d[i + 1].s == "the engine failed" && d[i + 1].kind == DetailLine::info;
    expect(has_error, "agents: details show the error");
    // An error after a tool call: error, not tool; the next request of the conversation shows its own state.
    auto f1 = add(m, 30, chat(kSys, {"Build the docs"}, true));
    rec_run(*f1);
    rec_call(*f1, "bash", R"({"command": "make docs"})");
    rec_end(*f1, 31, true);
    rows = list_agents(m, 40);
    const AgentRow* docs = find(rows, "Build the docs");
    expect(docs && docs->state == "error", "agents: an error after a call is error: %s", docs ? docs->state.c_str() : "-");
    auto f2 = add(m, 41, chat(kSys, {"Build the docs", "It failed.", "Try again"}, true));
    rec_end(*f2, 42);
    rows = list_agents(m, 50);
    docs = find(rows, "Build the docs");
    expect(docs && docs->state == "done" && docs->requests == 2, "agents: a later request ends the error: %s",
           docs ? docs->state.c_str() : "-");

    // A title request alone, a summary request alone.
    Monitor t;
    auto x = add(t, 10, chat("Write a title for this chat.", {"hello"}, false));
    rec_end(*x, 11);
    auto y = add(t, 500, chat("Summarize the conversation.", {"the conversation"}, false));
    rec_end(*y, 501);
    rows = list_agents(t, 600);
    expect(rows.size() == 2 && rows[0].kind == "summary" && rows[1].kind == "title", "agents: helper kinds alone");
}

void test_cut_input() {
    // A long conversation: the monitor keeps 128K characters, so the input is not JSON; the messages are scanned.
    Monitor m;
    std::string big(140000, 'x');
    auto a = add(m, 10, "{\"model\": \"m\", \"system\": " + q("You are Claude Code.") +
                            ", \"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"Plan the release\"}]}, "
                            "{\"role\": \"assistant\", \"content\": " + q(big) + "}], \"tools\": [{\"name\": \"x\"}]}");
    {
        std::lock_guard lock(a->mu);
        expect(a->input.cut, "agents: the input is cut");
    }
    auto b = add(m, 20, "{\"model\": \"m\", \"system\": " + q("You are Claude Code.") +
                            ", \"messages\": [{\"role\": \"user\", \"content\": \"Plan the release\"}], \"tools\": []}");
    std::vector<AgentRow> rows = list_agents(m, 30);
    expect(rows.size() == 1 && rows[0].title == "Plan the release" && rows[0].requests == 2,
           "agents: a cut input groups by its kept messages (%zu rows, %s)", rows.size(),
           rows.empty() ? "" : rows[0].title.c_str());

    // The first user message itself is cut (a 40K-token prompt): its start is kept, so the request keeps its own
    // title and its turns stay one conversation; the title request beside it joins without lending its text.
    Monitor c;
    const std::string log = "Review the attached log and find the crash\n" + big;
    auto c1 = add(c, 100, chat(kSys, {log}, true));
    rec_end(*c1, 104);
    auto c2 = add(c, 105, chat(kSys, {log, "The crash is in parse().", "Fix it"}, true));
    rec_end(*c2, 109);
    auto ct = add(c, 109.5, chat("Write a title for the conversation.", {"Write a title for this conversation:\nReview the log"}, false));
    rec_end(*ct, 110);
    // The same in content parts (Anthropic), cut inside a text part, with its own title request.
    auto p1 = add(c, 300, "{\"model\": \"m\", \"system\": " + q("You are Claude Code.") +
                              ", \"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": " +
                              q("Port the parser to C++\n" + big) + "}]}], \"tools\": [{\"name\": \"x\"}]}");
    rec_end(*p1, 302);
    auto pt = add(c, 302.5, chat("Write a title for the conversation.", {"Write a title for this conversation:\nPort"}, false));
    rec_end(*pt, 303);
    // A system prompt cut before any user message: no task; the title request still does not name it.
    auto s1 = add(c, 500, chat("You are a coding agent.\n" + big, {"Hello"}, true));
    rec_end(*s1, 502);
    auto st = add(c, 502.5, chat("Write a title for the conversation.", {"Write a title for this conversation:\nHello"}, false));
    rec_end(*st, 503);
    for (const auto& r : {c1, c2, p1, s1}) {
        std::lock_guard lock(r->mu);
        expect(r->input.cut, "agents: the long inputs are cut");
    }
    rows = list_agents(c, 600);
    const AgentRow* crash = find(rows, "Review the attached log and find the crash");
    const AgentRow* port = find(rows, "Port the parser to C++");
    const AgentRow* bare = find(rows, "request " + s1->id);
    std::string all;
    for (const AgentRow& r : rows) all += r.title + " (" + std::to_string(r.requests) + ") | ";
    expect(rows.size() == 3 && crash && port && bare, "agents: cut first messages keep their own titles: %s", all.c_str());
    expect(crash && crash->requests == 3 && crash->kind == "main" && port && port->requests == 2 && bare &&
               bare->requests == 2,
           "agents: the cut turns are one conversation, each title request joins it: %s", all.c_str());
    for (const AgentRow& r : rows)
        expect(r.title.find("Write a title") == std::string::npos, "agents: no row titled by a title request: %s",
               r.title.c_str());
    if (crash) {
        std::vector<DetailLine> d = agent_details(c, crash->key, 0);
        expect(d.size() > 1 && d[1].s == "Review the attached log and find the crash",
               "agents: the cut request's details show its own task: %s", d.size() > 1 ? d[1].s.c_str() : "");
    }
    if (bare) {
        std::vector<DetailLine> d = agent_details(c, bare->key, 0);
        expect(d.size() > 1 && d[1].s == "(no user message)", "agents: no task, not the title request's: %s",
               d.size() > 1 ? d[1].s.c_str() : "");
    }

    // The cut inside an escape: backslashes (2 characters each) and controls (6 each); six prefix lengths put the cut
    // at every offset of an escape, and each request still keeps its task.
    for (const std::string& fill : {std::string(70000, '\\'), std::string(30000, '\x01')}) {
        Monitor e;
        int cut = 0, found = 0;
        for (int k = 0; k < 6; ++k) {
            auto r = add(e, 10.0 * (k + 1), chat(kSys, {"Escape case " + std::string(static_cast<size_t>(k + 1), 'k') + "\n" + fill}, true));
            rec_end(*r, 10.0 * (k + 1) + 1);
            std::lock_guard lock(r->mu);
            cut += r->input.cut;
        }
        rows = list_agents(e, 100);
        std::string titles;
        for (const AgentRow& r : rows) titles += r.title + " | ";
        for (int k = 0; k < 6; ++k) found += find(rows, "Escape case " + std::string(static_cast<size_t>(k + 1), 'k')) != nullptr;
        expect(cut == 6 && found == 6, "agents: cut inside escapes (%zu-byte fill): %d cut, %d titles: %s", fill.size(),
               cut, found, titles.c_str());
    }
}

void test_wrapping() {
    Monitor m;
    std::string task = "Line one is short.\n\n\n\nThe second paragraph is long enough to need more than one line at a "
                       "width of thirty columns, with words.\n\tIndented\x1b[31m red";
    auto a = add(m, 10, chat("s", {task}, true));
    rec_run(*a);
    // CJK (3 bytes, 2 columns each) and a long word without spaces.
    rec_think(*a, "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD\xA0\xE5\xA5\xBD "
              "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz");
    rec_write(*a, "Answer.");
    rec_call(*a, "write", R"({"content": "new text\nline 2", "filePath": "C:/proj/a.txt"})");
    const std::string key = list_agents(m, 20)[0].key;
    for (int w : {30, 10, 9}) {
        std::vector<DetailLine> d = agent_details(m, key, w);
        bool fits = true, valid = true, clean = true;
        for (const DetailLine& l : d) {
            if (l.kind == DetailLine::info) continue;
            fits &= columns(l.s) <= static_cast<size_t>(w);
            valid &= text::utf8_valid(l.s);
            clean &= l.s.find('\x1b') == std::string::npos && l.s.find('\t') == std::string::npos;
        }
        expect(fits && valid && clean, "agents: width %d: fits %d, valid UTF-8 %d, no controls %d", w, fits, valid, clean);
    }
    std::vector<DetailLine> d = agent_details(m, key, 30);
    std::vector<std::string> text;
    for (const DetailLine& l : d)
        if (l.kind == DetailLine::text) text.push_back(l.s);
    const std::vector<std::string> want = {"Line one is short.", "", "The second paragraph is long", "enough to need more than one",
                                           "line at a width of thirty", "columns, with words.", "    Indented?[31m red"};
    expect(text == want, "agents: wrapped task: %s", join(text).c_str());
    std::vector<DetailLine> flat = agent_details(m, key, 0);
    text.clear();
    for (const DetailLine& l : flat)
        if (l.kind == DetailLine::text) text.push_back(l.s);
    expect(text.size() == 4 && text[2].size() > 100, "agents: width 0: one line per line (%zu)", text.size());
    std::string calls;
    for (const DetailLine& l : flat)
        if (l.kind == DetailLine::call) calls += l.s + "|";
    expect(calls == "write  C:/proj/a.txt|", "agents: the call's main argument is the path: %s", calls.c_str());
    d = agent_details(m, key, 10);
    std::string cjk;
    for (const DetailLine& l : d)
        if (l.kind == DetailLine::thinking) cjk += l.s + "|";
    expect(cjk == "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD\xA0|\xE5\xA5\xBD\xE4\xBD\xA0\xE5\xA5\xBD|abcdefghij|"
                  "klmnopqrst|uvwxyzabcd|efghijklmn|opqrstuvwx|yz|",
           "agents: CJK by columns, long words cut: %s", cjk.c_str());
}

// A full monitor: 100 requests of 10 conversations, 20 KB of input each. The first call reads every input; later
// calls only copy a few numbers per record. Returns the median of the later calls in ms.
double speed(double& first_ms) {
    Monitor m;
    const std::string pad(20000, 'p');
    for (int i = 0; i < 100; ++i) {
        auto r = add(m, 1000 + i, chat(kSys, {"Task " + std::to_string(i % 10), pad, "go on"}, true));
        rec_run(*r);
        rec_write(*r, pad);
        if (i < 96) rec_end(*r, 1000.5 + i);
    }
    double t0 = mono_ms();
    expect(list_agents(m, 1100).size() == 10, "agents: ten conversations");
    first_ms = mono_ms() - t0;
    std::vector<double> ms;
    for (int i = 0; i < 50; ++i) {
        t0 = mono_ms();
        list_agents(m, 1100);
        ms.push_back(mono_ms() - t0);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

void test_json() {
    Monitor m;
    const double now = unix_now();
    auto r = add(m, now - 5, chat(kSys, {"Fix \"it\" <b>now</b> please"}, true));
    rec_run(*r);
    {
        std::lock_guard lock(r->mu);
        r->asked = "any";
        r->model = "model-a";
        r->slot = 2;
    }
    json::Document d;
    const std::string list = agents_json(m, now, 60);
    expect(d.parse(list) && d.root()["agents"].size() == 1 && d.root()["now"].as_double() > 1.7e9, "agents: the list as JSON: %s",
           list.c_str());
    const json::Value& a = d.root()["agents"][0];
    expect(keys(a) == "key,title,state,kind,model,requests,tools,ctx_tokens,slot,started_at,last_at,active",
           "agents: the members of a row: %s", keys(a).c_str());
    expect(a["title"].as_string() == "Fix \"it\" <b>now</b> please" && a["model"].as_string() == "model-a" &&
               a["slot"].as_int64() == 2 && a["active"].as_bool() && a["state"].as_string() == "reading",
           "agents: a row's values: %s", list.c_str());
    const std::string key(a["key"].as_string());
    std::string detail;
    expect(!agent_json(m, "nope", detail) && detail.empty(), "agents: no details for an unknown key");
    expect(agent_json(m, key, detail) && d.parse(detail) && d.root()["key"].as_string() == key &&
               d.root()["lines"][0]["kind"].as_string() == "info" && d.root()["lines"][0]["s"].as_string() == "task" &&
               d.root()["lines"][1]["kind"].as_string() == "text",
           "agents: details as JSON: %s", detail.c_str());

    // The same conversation goes on with another model: one row, with the model of the latest request.
    rec_end(*r, now - 4);
    auto next = add(m, now - 3, chat(kSys, {"Fix \"it\" <b>now</b> please", "Done.", "Again"}, true));
    {
        std::lock_guard lock(next->mu);
        next->model = "model-b";
    }
    const std::vector<AgentRow> rows = list_agents(m, now);
    expect(rows.size() == 1 && rows[0].model == "model-b" && rows[0].requests == 2 && rows[0].slot == -1,
           "agents: a conversation that changes the model stays one row");
    expect(agents_json(Monitor(), now, 60).ends_with("\"agents\":[]}"), "agents: an empty list");
}

}  // namespace

void agents_tests() {
    test_grouping();
    test_kinds();
    test_cut_input();
    test_wrapping();
    test_json();
    double first = 0;
    const double later = speed(first);
    expect(later < 5, "agents: the list of 100 records takes %.2f ms", later);
    std::printf("agents: the list of 100 records: %.2f ms the first time, then %.3f ms\n", first, later);
}

}  // namespace nibbler::watch::test
