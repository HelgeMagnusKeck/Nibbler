// table_tests.cpp - the table of models (server/models/table.h) with a test kernel: who is let in when, what unloads
// and loads, what the clients of a model that fails are told, and which models are loaded side by side.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <random>
#include <thread>

#include "server/models/table.h"

using namespace nibbler;
using namespace std::chrono_literals;
using models::ModelState;
using models::Table;
namespace fs = std::filesystem;

namespace {

int checks = 0, failures = 0;

void check(bool ok, const char* what, int line) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

// Counts the engines that say they work.
class TestHost final : public Host {
public:
    void log(Level, std::string_view line) override {
        if (line == "begins" && (++turns, ++working > 1)) together = true;
        if (line == "ends") --working;
    }
    std::atomic<int> working = 0, turns = 0;
    std::atomic<bool> together = false;      // two worked at the same time
    std::string_view version() const override { return "test"; }
} host;

const fs::path root = fs::temp_directory_path() / std::format("nibbler_table_tests_{}", std::random_device{}());

std::string folder(const char* name) {
    fs::create_directories(root / name);
    std::ofstream(root / name / "model") << "test";
    return (root / name).string();
}

// What is free on the GPU of a maker while nothing is loaded; without it the test kernels do not know.
void free_on(const char* maker, const Memory& m) {
    std::ofstream(fs::path(TEST_GPU) / maker) << m.most << ' ' << m.gpu << ' ' << m.ram << ' ' << m.one << ' ' << m.mapped << ' ' << m.commit;
}
void no_gpu(const char* maker) { std::ofstream(fs::path(TEST_GPU) / maker) << "none"; }
void forget_gpus() {
    fs::remove_all(TEST_GPU);
    fs::create_directories(TEST_GPU);
}

std::shared_ptr<const models::KernelFile> kernel(const char* name = "test") {
    const auto files = fs::path(TEST_KERNEL) / name;
#ifdef _WIN32
    auto k = models::KernelFile::load(files / "kernel.dll", host);
#else
    auto k = models::KernelFile::load(files / "kernel.so", host);
#endif
    if (!k) {
        std::printf("FAILED: %s\n", k.error().message.c_str());
        std::exit(1);
    }
    return std::move(*k);
}

Table::Config two_models(const char* load_ms = "0") {
    Table::Config c;
    c.models = {{"a", folder("a"), "", {{"load-ms", load_ms}, {"context", "200"}}}, {"b", folder("b"), "", {{"load-ms", load_ms}}}};
    return c;
}

const auto stay = [] { return true; };

// Waits up to two seconds.
template <class F>
bool soon(F condition) {
    for (int i = 0; i < 400; ++i) {
        if (condition()) return true;
        std::this_thread::sleep_for(5ms);
    }
    return false;
}

void the_list() {
    auto c = two_models();
    c.models.push_back({"", folder("c"), "", {}});
    c.models.push_back({"", folder("c"), "", {}});
    c.models.push_back({"gone", (root / "nowhere").string(), "", {}});
    c.models.push_back({"wrong", folder("c"), "", {{"no-such-option", "1"}}});
    c.models.push_back({"other", folder("c"), "mars", {}});
    c.models.push_back({"test-2", folder("c"), "", {}});
    c.default_model = "b";
    Table t(c, {kernel()}, host);
    const auto l = t.list();
    CHECK(l.size() == 8);
    CHECK(l[0].id == "a" && l[0].kernel == "test" && l[0].context == 200 && l[0].state == ModelState::unloaded);
    CHECK(!l[0].is_default && l[1].is_default && l[1].context == 100);
    CHECK(l[2].id == "test" && l[3].id == "test-3" && l[7].id == "test-2");
    CHECK(l[4].id == "gone" && l[4].kernel.empty() && l[4].error.find("no kernel can load") != std::string::npos);
    CHECK(l[5].error.find("no-such-option") != std::string::npos);
    CHECK(l[6].error == "there is no kernel 'mars'");
    CHECK(t.find("a") && !t.find("nothing") && !t.find(""));
    CHECK(&t.default_model() == t.find("b") && t.loaded() == nullptr);
    CHECK(t.front(*t.find("a")).has_value() && !t.front(*t.find("gone")).has_value());
    CHECK(!t.acquire(*t.find("gone"), {}, stay).has_value());
    // A folder that appears later is found then.
    folder("nowhere");
    CHECK(t.load(*t.find("gone"), true).has_value());
    CHECK(t.status(*t.find("gone")).error.empty() && t.loaded() == t.find("gone"));
}

void turns() {
    Table t(two_models(), {kernel()}, host);
    auto &a = *t.find("a"), &b = *t.find("b");
    std::string name;
    const auto read = [&](Engine& e, const Need&) { name = e.extras(); };
    CHECK(!t.peek(a, read));
    std::atomic<bool> b_in = false, late_in = false, b_out = false;
    std::thread other, late;
    {
        auto one = t.acquire(a, {}, stay);
        CHECK(one.has_value() && one->engine().extras() == "\"a\"" && one->need().context == 200);
        auto two = t.acquire(a, {}, stay);   // nobody waits: at once
        CHECK(two.has_value() && t.status(a).running == 2);
        CHECK(t.peek(a, read) && name == "\"a\"" && !t.peek(b, read));
        other = std::thread([&] {
            auto l = t.acquire(b, {}, stay);
            b_in = l.has_value() && l->engine().extras() == "\"b\"";
            while (!b_out) std::this_thread::sleep_for(1ms);
        });
        CHECK(soon([&] { return t.status(b).waiting == 1; }));
        // Somebody waits for b: a new request for a queues behind.
        late = std::thread([&] { late_in = t.acquire(a, {}, stay).has_value(); });
        CHECK(soon([&] { return t.status(a).waiting == 1; }));
        std::this_thread::sleep_for(50ms);
        CHECK(!b_in && !late_in && t.loaded() == &a);
    }
    CHECK(soon([&] { return b_in.load(); }));
    CHECK(!late_in && t.loaded() == &b && t.status(b).running == 1 && t.status(a).waiting == 1);
    b_out = true;
    other.join(), late.join();
    CHECK(late_in && t.loaded() == &a);
}

void many() {
    Table t(two_models(), {kernel()}, host);
    std::vector<std::thread> threads;
    std::atomic<int> right = 0;
    for (int i = 0; i < 16; ++i)
        threads.emplace_back([&, i] {
            for (int n = 0; n < 12; ++n) {
                const char* want = (i + n) % 3 ? "a" : "b";
                const auto l = t.acquire(*t.find(want), {}, stay);
                right += l.has_value() && l->engine().extras() == std::format("\"{}\"", want);
            }
        });
    for (auto& th : threads) th.join();
    CHECK(right == 16 * 12);
    CHECK(t.status(*t.find("a")).running == 0 && t.status(*t.find("b")).running == 0);
}

void giving_up() {
    Table t(two_models(), {kernel()}, host);
    auto &a = *t.find("a"), &b = *t.find("b");
    const auto held = t.acquire(a, {}, stay);
    int asked = 0;
    const auto l = t.acquire(b, {}, [&] { return ++asked < 3; });
    CHECK(!l && asked == 3 && t.status(b).waiting == 0);
    // Nobody waits any more: a lets in at once again.
    CHECK(t.acquire(a, {}, [] { return false; }).has_value());
}

void no_switching() {
    auto c = two_models();
    c.switch_on_request = false;
    Table t(c, {kernel()}, host);
    auto &a = *t.find("a"), &b = *t.find("b");
    const auto none = t.acquire(a, {}, stay);
    CHECK(!none && none.error().fault == Fault::request && none.error().message.starts_with("the model a is not loaded:"));
    CHECK(t.acquire(a, true, stay).has_value());    // the request may ask for it all the same
    const auto other = t.acquire(b, {}, stay);
    CHECK(!other && other.error().message.find("(a is)") != std::string::npos);
    CHECK(t.load(b, true).has_value() && t.acquire(b, {}, stay).has_value());
    CHECK(!t.acquire(a, false, stay).has_value());
}

void by_hand() {
    Table t(two_models("100"), {kernel()}, host);
    auto &a = *t.find("a"), &b = *t.find("b");
    CHECK(t.load(a, false).has_value());
    CHECK(soon([&] { return t.status(a).state == ModelState::loading; }));
    CHECK(t.loaded() == nullptr && t.load(a, false).has_value());
    // Unloaded while it loads: it is loaded first, then goes.
    CHECK(t.unload(a, true).has_value() && t.status(a).state == ModelState::unloaded && t.loaded() == nullptr);
    CHECK(t.load(a, true).has_value() && t.status(a).state == ModelState::loaded && t.status(a).load_seconds >= 0.09);
    CHECK(t.load(a, true).has_value());
    {
        const auto l = t.acquire(a, {}, stay);
        const auto r = t.unload(a, false);
        CHECK(!r && r.error().fault == Fault::busy && r.error().message.starts_with("a is answering 1 request:"));
        CHECK(t.loaded() == &a);
        // A request that waits for b loses when b is unloaded.
        std::optional<Error> told;
        std::thread waiting([&] {
            if (auto w = t.acquire(b, {}, stay); !w) told = w.error();
        });
        CHECK(soon([&] { return t.status(b).waiting == 1; }));
        CHECK(t.unload(b, false).has_value());
        waiting.join();
        CHECK(told && told->fault == Fault::busy);
        CHECK(t.acquire(a, {}, stay).has_value());
    }
    std::atomic<bool> gone = false;
    std::thread waiting;
    {
        const auto l = t.acquire(a, {}, stay);
        waiting = std::thread([&] { gone = t.unload(a, true).has_value(); });
        std::this_thread::sleep_for(50ms);
        CHECK(!gone && t.loaded() == &a);
    }
    waiting.join();
    CHECK(gone && t.loaded() == nullptr);
    CHECK(t.unload(a, false).has_value());   // nothing to do
}

// What was found wrong once: turns that end in an unusual way.
void odd_turns() {
    Table t(two_models(), {kernel()}, host);
    auto &a = *t.find("a"), &b = *t.find("b");
    // The client that wanted b leaves while a is on its way out, held up by a look at its engine. Who wants a now must
    // not get the engine that is about to go.
    CHECK(t.load(a, true).has_value());
    std::atomic<bool> looking = false, look = true, b_waits = true;
    std::thread looks([&] {
        t.peek(a, [&](Engine&, const Need&) {
            looking = true;
            while (look) std::this_thread::sleep_for(1ms);
        });
    });
    CHECK(soon([&] { return looking.load(); }));
    std::thread leaves([&] { CHECK(!t.acquire(b, {}, [&] { return b_waits.load(); }).has_value()); });
    CHECK(soon([&] { return t.status(b).waiting == 1; }));
    std::this_thread::sleep_for(50ms);
    b_waits = false;
    leaves.join();
    std::atomic<bool> in = false;
    std::thread late([&] {
        const auto l = t.acquire(a, {}, stay);
        in = true;
        CHECK(l.has_value() && l->engine().extras() == "\"a\"");
    });
    std::this_thread::sleep_for(50ms);
    CHECK(!in);
    look = false;
    looks.join(), late.join();
    CHECK(in && t.loaded() == &a);

    // A request that may not load its model waits behind somebody's load, and does not undo it.
    std::thread loads, stays;
    {
        const auto l = t.acquire(a, {}, stay);
        loads = std::thread([&] { CHECK(t.load(b, true).has_value()); });
        std::this_thread::sleep_for(50ms);
        stays = std::thread([&] {
            const auto r = t.acquire(a, false, stay);
            CHECK(!r && r.error().fault == Fault::request && r.error().message.starts_with("the model a is not loaded (b is)"));
        });
        CHECK(soon([&] { return t.status(a).waiting == 1; }));
    }
    loads.join(), stays.join();
    CHECK(t.loaded() == &b);

    // The server ends: who waits is told, nothing more is loaded, and who runs goes on.
    std::thread waits;
    {
        const auto l = t.acquire(b, {}, stay);
        waits = std::thread([&] {
            const auto r = t.acquire(a, {}, stay);
            CHECK(!r && r.error().fault == Fault::busy && r.error().message == "the server is stopping");
        });
        CHECK(soon([&] { return t.status(a).waiting == 1; }));
        t.end_waiting();
        waits.join();
        CHECK(l && t.loaded() == &b && !t.load(a, true).has_value());
    }
    t.close();
    CHECK(t.loaded() == nullptr && t.status(a).state == ModelState::unloaded);
}

void failing() {
    Table t(two_models("50"), {kernel()}, host);
    auto &a = *t.find("a"), &b = *t.find("b");
    std::ofstream(root / "b" / "broken") << "x";
    std::atomic<int> refused = 0;
    std::vector<std::thread> threads;
    for (int i = 0; i < 3; ++i)
        threads.emplace_back([&] {
            const auto l = t.acquire(b, {}, stay);
            refused += !l && l.error().fault == Fault::busy && l.error().message == "b could not be loaded: the file is broken";
        });
    for (auto& th : threads) th.join();
    CHECK(refused == 3);
    CHECK(t.status(b).error == "the file is broken" && t.status(b).state == ModelState::unloaded);
    // A model that has just failed does not push another one out.
    CHECK(t.acquire(a, {}, stay).has_value());
    CHECK(!t.acquire(b, {}, stay).has_value() && t.loaded() == &a);
    fs::remove(root / "b" / "broken");
    CHECK(!t.acquire(b, {}, stay).has_value() && t.loaded() == &a);
    CHECK(t.load(b, true).has_value() && t.status(b).error.empty() && t.acquire(b, {}, stay).has_value());

    // What is known before the load keeps the loaded model where it is, even while it answers.
    std::ofstream(root / "a" / "impossible") << "x";
    {
        const auto l = t.acquire(b, {}, stay);
        const auto r = t.load(a, true);
        CHECK(l && !r && r.error().message == "a could not be loaded: the options do not fit together");
    }
    CHECK(!t.acquire(a, {}, stay).has_value() && t.loaded() == &b && t.status(a).error == "the options do not fit together");
    // Unless it is the memory, which the loaded model still has.
    fs::rename(root / "a" / "impossible", root / "a" / "full");
    CHECK(!t.load(a, true).has_value() && t.loaded() == nullptr);
    fs::remove(root / "a" / "full");
    CHECK(t.load(a, true).has_value() && t.loaded() == &a);
}

void memory() {
    auto c = two_models();
    c.models[1].options.emplace_back("mib", "2048");
    free_on("nvidia", {.most = 1ull << 30});
    Table t(c, {kernel()}, host);
    CHECK(t.load(*t.find("a"), true).has_value());
    const auto r = t.load(*t.find("b"), true);
    CHECK(!r && r.error().message.find("needs 2.0 GiB of GPU memory and 1.0 GiB are free") != std::string::npos);
    free_on("nvidia", {.most = 3ull << 30});
    CHECK(t.load(*t.find("b"), true).has_value());
    t.close();
    forget_gpus();
}

// Three models, each with a kernel of its own, all of which take turns and work all the time.
struct SideBySide {
    Table::Config config;
    std::unique_ptr<Table> table;

    SideBySide() {
        const std::pair<const char*, const char*> names[] = {{"a", "test"}, {"b", "test_b"}, {"c", "test_c"}};
        for (const auto& [name, kernel] : names)
            config.models.push_back({name, folder(name), kernel, {{"turns", "on"}, {"mib", "4096"}, {"pinned-mib", "4096"}}});
        config.side_by_side = true;
        config.free_ram = 8ull << 30;
        gpu({0, 10ull << 30, 40ull << 30});
    }
    ~SideBySide() {
        table.reset();
        forget_gpus();
    }
    // Of the first three.
    void gpu(const Memory& free) { free_on("nvidia", free); }
    Table& open() {
        table.reset();
        host.working = 0, host.turns = 0, host.together = false;
        table = std::make_unique<Table>(config, std::vector{kernel(), kernel("test_b"), kernel("test_c"), kernel("test_other")}, host);
        return *table;
    }
    std::string loaded() const {
        std::string s;
        for (const auto& m : table->list())
            if (m.state == ModelState::loaded) s += m.id;
        return s;
    }
};

void side_by_side() {
    SideBySide s;
    Table& t = s.open();
    auto &a = *t.find("a"), &b = *t.find("b"), &c = *t.find("c");
    CHECK(t.load(a, true).has_value() && t.load(b, true).has_value() && s.loaded() == "ab" && t.loaded() == &b);
    std::string name;
    CHECK(t.peek(a, [&](Engine& e, const Need&) { name = e.extras(); }) && name == "\"a\"");
    {
        const auto one = t.acquire(a, {}, stay), two = t.acquire(b, {}, stay);
        CHECK(one && two && one->engine().extras() == "\"a\"" && two->engine().extras() == "\"b\"");
        CHECK(t.status(a).running == 1 && t.status(b).running == 1);
        CHECK(!t.unload(a, false).has_value() && s.loaded() == "ab");
    }
    CHECK(soon([] { return host.turns > 20; }) && !host.together);
    // There is no room for a third one: the one used longest ago goes.
    CHECK(t.acquire(a, {}, stay).has_value());
    CHECK(t.load(c, true).has_value() && s.loaded() == "ac");
    CHECK(t.acquire(a, {}, stay).has_value());
    // A busy one is spared while an idle one is there, and goes on answering new requests; b waits for nobody.
    {
        const auto held = t.acquire(c, {}, stay);
        CHECK(t.acquire(b, {}, stay).has_value() && s.loaded() == "bc");
        const auto also = t.acquire(b, {}, stay);
        // Now both are busy: a waits for the one used longest ago, and only that one takes no new requests.
        std::atomic<bool> in = false, late = false;
        std::thread waits([&] { in = t.acquire(a, {}, stay).has_value(); });
        CHECK(soon([&] { return t.status(a).waiting == 1; }));
        std::this_thread::sleep_for(20ms);
        CHECK(!in && t.acquire(b, {}, stay).has_value());
        std::thread behind([&] { late = t.acquire(c, {}, stay).has_value(); });
        CHECK(soon([&] { return t.status(c).waiting == 1; }) && !late);
        { const auto ends = std::move(const_cast<Result<Table::Lease>&>(held)); }
        waits.join(), behind.join();
        CHECK(in && late && !t.status(a).running);
    }
    CHECK(!host.together);
}

// Where only one model is loaded at a time an engine is told so: it may use the GPU between its requests too.
void alone() {
    SideBySide s;
    s.config.side_by_side = false;
    Table& t = s.open();
    CHECK(t.load(*t.find("a"), true).has_value() && t.load(*t.find("b"), true).has_value() && s.loaded() == "b");
    std::this_thread::sleep_for(20ms);
    CHECK(host.turns == 0);
}

void side_by_side_limits() {
    SideBySide s;
    // The system's memory counts too, with what must stay free.
    s.gpu({0, 100ull << 30, 15ull << 30});
    {
        Table& t = s.open();
        CHECK(t.load(*t.find("a"), true).has_value() && t.load(*t.find("b"), true).has_value() && s.loaded() == "b");
    }
    // One memory for both.
    s.gpu({0, 0, 23ull << 30, true});
    {
        Table& t = s.open();
        CHECK(t.load(*t.find("a"), true).has_value() && t.load(*t.find("b"), true).has_value() && s.loaded() == "b");
    }
    s.gpu({0, 0, 24ull << 30, true});
    {
        Table& t = s.open();
        CHECK(t.load(*t.find("a"), true).has_value() && t.load(*t.find("b"), true).has_value() && s.loaded() == "ab");
    }
    // What the GPU may map of the system's memory has a limit of its own.
    for (const bool fits : {false, true}) {
        s.gpu({0, 100ull << 30, 100ull << 30, false, (8ull << 30) - (fits ? 0 : 1)});
        Table& t = s.open();
        CHECK(t.load(*t.find("a"), true).has_value() && t.load(*t.find("b"), true).has_value() && s.loaded() == (fits ? "ab" : "b"));
    }
    // So has what both together may take.
    for (const bool fits : {false, true}) {
        s.gpu({0, 100ull << 30, 100ull << 30, false, UINT64_MAX, (16ull << 30) - (fits ? 0 : 1)});
        Table& t = s.open();
        CHECK(t.load(*t.find("a"), true).has_value() && t.load(*t.find("b"), true).has_value() && s.loaded() == (fits ? "ab" : "b"));
    }
    s.gpu({0, 100ull << 30, 100ull << 30});
    // One that takes no turns is alone, and so is a second model of the same kernel.
    s.config.models[2].options[0].second = "off";
    {
        Table& t = s.open();
        CHECK(t.load(*t.find("a"), true).has_value() && t.load(*t.find("b"), true).has_value());
        CHECK(t.load(*t.find("c"), true).has_value() && s.loaded() == "c");
        CHECK(t.load(*t.find("a"), true).has_value() && s.loaded() == "a");
    }
    s.config.models[1].kernel = "test";
    {
        Table& t = s.open();
        CHECK(t.load(*t.find("a"), true).has_value() && t.load(*t.find("b"), true).has_value() && s.loaded() == "b");
    }
}

// A model on the GPU of another maker needs nothing of the first one's memory, and a computer without such a GPU keeps
// what it has loaded.
void two_makers() {
    SideBySide s;
    s.config.models[2].kernel = "test_other";
    free_on("amd", {0, 3ull << 30, 40ull << 30});
    Table& t = s.open();
    auto &a = *t.find("a"), &b = *t.find("b"), &c = *t.find("c");
    CHECK(kernel()->gpu() == "nvidia" && kernel("test_other")->gpu() == "amd");
    CHECK(t.load(a, true).has_value() && t.load(b, true).has_value() && s.loaded() == "ab");
    no_gpu("amd");
    const auto r = t.load(c, true);
    CHECK(!r && r.error().message == "c could not be loaded: there is no GPU of amd" && s.loaded() == "ab");
    free_on("amd", {0, 5ull << 30, 40ull << 30});
    CHECK(t.load(c, true).has_value() && s.loaded() == "abc");
    CHECK(soon([] { return host.turns > 20; }) && !host.together);
}

// What loaded models hold, and that a plan gets what counts as free.
void holding() {
    SideBySide s;
    s.config.models.push_back({"d", folder("d"), "test_other", {{"turns", "on"}, {"mib", "3072"}, {"pinned-mib", "1024"}}});
    s.config.freed = {{{"nvidia", {1, 2, 0}}}, 3};
    free_on("amd", {0, 8ull << 30, 40ull << 30});
    s.gpu({0, 10ull << 30, 60ull << 30});
    Table& t = s.open();
    const auto detail = [&](const char* id) { return t.status(*t.find(id)).need.detail; };
    CHECK(detail("a") == "[1,2,3]" && detail("d") == "[0,0,3]");
    auto h = t.held();
    CHECK(h.gpus.empty() && h.ram > 0);
    for (const char* id : {"a", "b", "d"}) CHECK(t.load(*t.find(id), true).has_value());
    CHECK(s.loaded() == "abd");
    h = t.held();
    CHECK(h.gpus.size() == 2 && h.gpus["nvidia"].gpu == 8ull << 30 && h.gpus["nvidia"].mapped == 8ull << 30);
    CHECK(h.gpus["amd"].gpu == 3ull << 30 && h.gpus["amd"].mapped == 1ull << 30);
    CHECK(t.unload(*t.find("a"), true).has_value());
    CHECK(t.held().gpus["nvidia"].gpu == 4ull << 30);
}

// Models the settings keep, and those they let go after a while.
void keeping() {
    SideBySide s;
    s.config.models[0].keep = true;
    s.config.models[1].unload_after_s = 1;
    Table& t = s.open();
    auto &a = *t.find("a"), &b = *t.find("b"), &c = *t.find("c");
    CHECK(t.load(a, true).has_value() && t.load(b, true).has_value() && t.acquire(b, {}, stay).has_value());
    CHECK(t.load(c, true).has_value() && s.loaded() == "ac");
    s.gpu({0, 7ull << 30, 40ull << 30});
    CHECK(t.unload(c, true).has_value());
    const auto r = t.load(b, true);
    CHECK(!r && r.error().message.find("keepLoaded") != std::string::npos && s.loaded() == "a");
    s.gpu({0, 10ull << 30, 40ull << 30});
    CHECK(t.load(b, true).has_value() && s.loaded() == "ab");
    {
        const auto l = t.acquire(b, {}, stay);
        std::this_thread::sleep_for(1100ms);
        CHECK(s.loaded() == "ab");
    }
    CHECK(soon([&] { return s.loaded() == "a"; }));
}

void closing() {
    Table t(two_models("50"), {kernel()}, host);
    auto &a = *t.find("a"), &b = *t.find("b");
    std::optional<Error> told;
    std::thread waiting, closer;
    {
        const auto l = t.acquire(a, {}, stay);
        waiting = std::thread([&] {
            if (auto w = t.acquire(b, {}, stay); !w) told = w.error();
        });
        CHECK(soon([&] { return t.status(b).waiting == 1; }));
        closer = std::thread([&] { t.close(); });
        waiting.join();
        CHECK(told && told->message == "the server is stopping" && t.loaded() == &a);
    }
    closer.join();
    CHECK(t.loaded() == nullptr && !t.acquire(a, {}, stay).has_value() && !t.load(a, true).has_value());
}

}  // namespace

int main() {
    fs::remove_all(root);
    forget_gpus();
    the_list(), turns(), many(), giving_up(), no_switching(), by_hand(), odd_turns(), failing(), memory();
    side_by_side(), alone(), side_by_side_limits(), two_makers(), holding(), keeping(), closing();
    fs::remove_all(root);
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
