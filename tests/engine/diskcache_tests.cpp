// diskcache_tests.cpp - the conversation cache's disk store (src/engine/README "Disk store", docs/LEVERS.md 70) through
// fp4::Engine, as the server runs it: an engine answers a turn and closes (the stop writes its conversations), a
// second engine opens on the same folder and answers the next turn from the stored conversation.
//
//   engine_diskcache_tests identity [--dir D] [--ngram-ssd]
//       the next turn after the restart gives the tokens, logprobs and alternatives (FNV digest) and the cached count
//       of the same turn in the first engine, which never left the GPU (the same conversation under another
//       cache_salt); with NIBBLER_PROMPT_K8=0 also those of a cold read (the 8-bit prompt path reads the last turn's
//       reply in another form than the decode that wrote it, as forward_tests cache identity notes). Files of another
//       fingerprint, short ones and ones with a damaged header are deleted at the start; one with a damaged page is
//       deleted when a request reads it, and that request reads cold. Two engine starts, ~30-40 s.
//   engine_diskcache_tests speed N [--dir D] [--ngram-ssd]
//       an N-token conversation: the stop's time and the file's size; after the restart the first token of the next
//       turn from the store and from a cold read (what a restart without the store costs).
//
// Loads the model twice: run through tools\gpu.ps1 (NIBBLER_MODELS set). D: an empty folder of the test's own (default
// disk-store-test beside the program); its *.nkv files are deleted first.
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <format>
#include <fstream>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "src/engine/disk_store.h"
#include "src/model/devdirs.h"
#include "src/server/engine_api.h"
#include "src/text/tokenizer.h"

namespace {

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fails;
    std::fflush(stdout);
    return ok;
}

class Wait final : public fp4::Sink {
public:
    void tokens(std::span<const int32_t> ids, std::span<const fp4::TokenInfo> info) override {
        std::lock_guard l(mu_);
        if (ids_.empty()) first_ = Clock::now();
        ids_.insert(ids_.end(), ids.begin(), ids.end());
        info_.insert(info_.end(), info.begin(), info.end());
    }
    void done(fp4::Finish f) override {
        std::lock_guard l(mu_);
        fin_ = f;
        over_ = true;
        cv_.notify_all();
    }
    fp4::Finish wait() {
        std::unique_lock l(mu_);
        cv_.wait(l, [&] { return over_; });
        return fin_;
    }
    std::vector<int32_t> ids_;
    std::vector<fp4::TokenInfo> info_;
    Clock::time_point first_{};

private:
    std::mutex mu_;
    std::condition_variable cv_;
    fp4::Finish fin_;
    bool over_ = false;
};

struct Got {
    bool ok = false;
    std::vector<int32_t> ids;
    uint64_t digest = 0;
    int cached = 0;
    double first_ms = 0;   // submit to the first token
};

void mix(uint64_t& h, const void* p, size_t n) {
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
}

Got run(fp4::Engine& e, const std::vector<int32_t>& prompt, const char* salt, bool cache, int max_tokens) {
    fp4::RequestSpec spec;
    spec.ids = prompt;
    spec.sampling.temperature = 0;
    spec.max_tokens = max_tokens;
    spec.top_logprobs = fp4::kMaxTopLogprobs;
    spec.cache_salt = salt;
    spec.cache_prompt = cache;
    Wait w;
    Got g;
    const auto t0 = Clock::now();
    if (!e.submit(spec, &w)) return g;
    const fp4::Finish f = w.wait();
    g.ok = f.reason == fp4::FinishReason::stop || f.reason == fp4::FinishReason::length;
    g.ids = w.ids_;
    g.cached = f.cached_tokens;
    g.first_ms = w.ids_.empty() ? -1 : std::chrono::duration<double, std::milli>(w.first_ - t0).count();
    uint64_t h = 1469598103934665603ull;
    mix(h, g.ids.data(), g.ids.size() * 4);
    for (const fp4::TokenInfo& t : w.info_) {
        mix(h, &t.logprob, 4);
        mix(h, &t.n_top, 4);
        mix(h, t.top_ids.data(), static_cast<size_t>(t.n_top) * 4);
        mix(h, t.top_logprobs.data(), static_cast<size_t>(t.n_top) * 4);
    }
    g.digest = h;
    return g;
}

std::vector<int32_t> file_tokens(const fp4::text::Tokenizer& tok, const char* rel) {
    std::ifstream f(std::string(FP4_REPO_DIR) + "/" + rel, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::vector<int32_t> ids;
    tok.encode(ss.str(), ids);
    return ids;
}

// n tokens of the repo's sources, one file after another
std::vector<int32_t> source_tokens(const fp4::text::Tokenizer& tok, size_t n, size_t skip_files = 0) {
    static const char* files[] = {"src/engine/core.cpp", "src/server/server.cpp", "src/engine/batch.cpp",
                                  "src/engine/generate.cpp", "src/engine/cache.cpp", "src/server/generate.cpp",
                                  "src/engine/README.md"};
    std::vector<int32_t> ids;
    for (size_t i = skip_files; ids.size() < n && i < skip_files + 64; ++i) {
        const std::vector<int32_t> t = file_tokens(tok, files[i % std::size(files)]);
        ids.insert(ids.end(), t.begin(), t.end());
    }
    ids.resize(std::min(ids.size(), n));
    return ids;
}

std::vector<std::filesystem::path> stored(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec))
        if (e.path().extension() == ".nkv") out.push_back(e.path());
    return out;
}

std::vector<uint8_t> slurp(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

void spill(const std::filesystem::path& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

// A stored file's cache_salt (disk_store.cpp's header: 36 fixed bytes, the fingerprint, three sizes, the salt)
std::string salt_of(const std::vector<uint8_t>& b) {
    uint32_t n = 0;
    if (b.size() < 40) return "?";
    std::memcpy(&n, b.data() + 36, 4);
    const size_t at = 40 + n + 24;
    uint32_t s = 0;
    if (b.size() < at + 4) return "?";
    std::memcpy(&s, b.data() + at, 4);
    return b.size() < at + 4 + s ? "?" : std::string(reinterpret_cast<const char*>(b.data() + at + 4), s);
}

void reseal(std::vector<uint8_t>& b) {   // the header sum again after an edit of the header
    uint32_t head = 0;
    std::memcpy(&head, b.data() + 12, 4);
    const uint64_t sum = fp4::engine::disk_sum(b.data() + 32, head - 32);
    std::memcpy(b.data() + 24, &sum, 8);
}

bool env_is(const char* name, const char* value) {
    const char* e = std::getenv(name);
    return e && std::strcmp(e, value) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "identity";
    int n_speed = 16384;
    std::filesystem::path dir = std::filesystem::path(argv[0]).parent_path() / "disk-store-test";
    bool ngram_ssd = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--ngram-ssd") ngram_ssd = true;
        else n_speed = std::atoi(a.c_str());
    }
    fp4::text::Tokenizer tok;
    std::string err;
    const std::string model = fp4::model::dev_model_dir();
    if (!tok.load(model, &err)) {
        std::printf("tokenizer: %s\n", err.c_str());
        return 1;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    for (const auto& p : stored(dir)) std::filesystem::remove(p, ec);
    fp4::Settings s;
    s.model_dir = model;
    s.drafter_dir = fp4::model::dev_drafter_dir();
    s.w4_file = fp4::model::dev_w4_file();
    s.max_context = 65536;
    s.slots = 2;
    s.kv_gib = 4;
    s.snapshots = 16;
    s.ngram_ssd = ngram_ssd;
    s.kv_disk_dir = dir.string();
    s.version = "test";
    auto open = [&](const char* name) -> std::unique_ptr<fp4::Engine> {
        const auto t0 = Clock::now();
        auto e = fp4::Engine::open(s);
        if (!e) {
            std::printf("%s: the engine did not start: %s\n", name, e.error().message.c_str());
            return nullptr;
        }
        std::printf("%s: engine open in %.1f s\n", name, secs(t0));
        std::fflush(stdout);
        return std::move(*e);
    };
    auto close = [&](std::unique_ptr<fp4::Engine>& e, const char* name) {
        const auto t0 = Clock::now();
        e.reset();
        std::printf("%s: engine closed in %.2f s (the disk store's line above says how long the writes took)\n", name, secs(t0));
        uint64_t total = 0;
        for (const auto& p : stored(dir)) {
            const uint64_t b = std::filesystem::file_size(p, ec);
            total += b;
            std::printf("  stored %s: %.1f MB, salt \"%s\"\n", p.filename().string().c_str(), b / 1e6, salt_of(slurp(p)).c_str());
        }
        std::printf("  %zu files, %.1f MB\n", stored(dir).size(), total / 1e6);
        std::fflush(stdout);
    };

    if (mode == "speed") {
        const std::vector<int32_t> p1 = source_tokens(tok, static_cast<size_t>(n_speed));
        auto a = open("engine A");
        if (!a) return 1;
        const Got t1 = run(*a, p1, "", true, 16);
        std::printf("turn 1: %zu tokens, %s, first token after %.0f ms\n", p1.size(), t1.ok ? "ok" : "FAILED", t1.first_ms);
        close(a, "engine A");
        std::vector<int32_t> p2 = p1;
        p2.insert(p2.end(), t1.ids.begin(), t1.ids.end());
        const std::vector<int32_t> more = source_tokens(tok, 200, 3);
        p2.insert(p2.end(), more.begin(), more.end());
        auto b = open("engine B (restart)");
        if (!b) return 1;
        // a short unrelated turn first, so neither measured turn pays the engine's first-use costs
        const Got warm = run(*b, source_tokens(tok, 2000, 5), "warm", true, 16);
        const Got from_disk = run(*b, p2, "", true, 16);
        const Got cold = run(*b, p2, "", false, 16);
        const Got gpu = run(*b, p2, "", true, 16);   // the same turn resumed from the GPU pool, for comparison
        std::printf("RESULT speed %zu-token turn 2 after a restart: from the disk store first token %.0f ms (%d cached), "
                    "cold read %.0f ms (%d cached), from the GPU pool %.0f ms (%d cached); disk == GPU pool tokens: %s, "
                    "disk == cold: %s\n",
                    p2.size(), from_disk.first_ms, from_disk.cached, cold.first_ms, cold.cached, gpu.first_ms, gpu.cached,
                    from_disk.ids == gpu.ids ? "yes" : "no",
                    from_disk.ids == cold.ids ? "yes" : "no (expected with the 8-bit prompt path: a cold read takes turn 1's reply in another form)");
        close(b, "engine B");
        return warm.ok && from_disk.ok && cold.ok && gpu.ok && from_disk.cached > 0 ? 0 : 1;
    }
    if (mode != "identity") {
        std::printf("modes: identity, speed N\n");
        return 2;
    }

    const std::vector<int32_t> p1 = source_tokens(tok, 6000);
    std::vector<int32_t> p2, p3;
    Got r2gpu, r2cold;
    const bool plain = env_is("NIBBLER_PROMPT_K8", "0");
    {
        auto a = open("engine A");
        if (!expect(a != nullptr, "engine A started")) return 1;
        const Got r1 = run(*a, p1, "", true, 24);
        expect(r1.ok && r1.ids.size() == 24 && r1.cached == 0, "turn 1: 24 tokens from a cold read");
        const Got r1ref = run(*a, p1, "ref", true, 24);
        expect(r1ref.ok && r1ref.ids == r1.ids && r1ref.digest == r1.digest && r1ref.cached == 0,
               "turn 1 under another cache_salt: read cold, the same tokens and logprobs");
        p2 = p1;
        p2.insert(p2.end(), r1.ids.begin(), r1.ids.end());
        const std::vector<int32_t> more = source_tokens(tok, 300, 3);
        p2.insert(p2.end(), more.begin(), more.end());
        r2gpu = run(*a, p2, "ref", true, 32);
        expect(r2gpu.ok && r2gpu.cached > 5000, std::format("turn 2 from the GPU pool: {} cached", r2gpu.cached));
        if (plain) r2cold = run(*a, p2, "", false, 32);
        close(a, "engine A");
    }
    std::vector<std::filesystem::path> files = stored(dir);
    expect(files.size() == 2, std::format("the stop stored both conversations ({} files)", files.size()));
    std::filesystem::path f_plain, f_ref;
    for (const auto& p : files) (salt_of(slurp(p)) == "ref" ? f_ref : f_plain) = p;
    if (!expect(!f_plain.empty() && !f_ref.empty(), "one file per cache_salt")) return 1;
    // files the next start must delete: cut short, a damaged header, another fingerprint (its header sum made right)
    std::vector<uint8_t> b = slurp(f_plain);
    const std::filesystem::path cut = dir / "0000000000000001.nkv", bad_head = dir / "0000000000000002.nkv",
                                other = dir / "0000000000000003.nkv";
    spill(cut, std::vector<uint8_t>(b.begin(), b.end() - 4096));
    std::vector<uint8_t> h = b;
    h[200] ^= 1;
    spill(bad_head, h);
    std::vector<uint8_t> o = b;
    o[44] ^= 0x20;   // a letter of the fingerprint ("nibbler test; ...")
    reseal(o);
    spill(other, o);
    const std::filesystem::path foreign = dir / u8"\u65e5\u672c.nkv";   // a name many code pages cannot hold: not ours
    spill(foreign, {1, 2, 3});
    // a damaged page in the other conversation: found only when a request reads it
    std::vector<uint8_t> r = slurp(f_ref);
    uint32_t head = 0;
    std::memcpy(&head, r.data() + 12, 4);
    r[head + 1000] ^= 0x55;
    spill(f_ref, r);
    {
        auto e = open("engine B (restart)");
        if (!expect(e != nullptr, "engine B started")) return 1;
        expect(!std::filesystem::exists(cut) && !std::filesystem::exists(bad_head) && !std::filesystem::exists(other),
               "the start deleted the short file, the damaged header and the other fingerprint's file");
        expect(std::filesystem::exists(foreign), "the start left a file with a name outside the code page alone");
        std::filesystem::remove(foreign);
        expect(std::filesystem::exists(f_plain) && std::filesystem::exists(f_ref), "the start kept the two stored conversations");
        const Got r2disk = run(*e, p2, "", true, 32);
        expect(r2disk.ok && r2disk.cached == r2gpu.cached,
               std::format("turn 2 after the restart: {} cached (the GPU pool's resume: {})", r2disk.cached, r2gpu.cached));
        expect(r2disk.ids == r2gpu.ids && r2disk.digest == r2gpu.digest,
               std::format("turn 2 after the restart: the same {} tokens, logprobs and alternatives as without the restart",
                           r2gpu.ids.size()));
        if (plain)
            expect(r2disk.ids == r2cold.ids && r2disk.digest == r2cold.digest,
                   "turn 2 after the restart: the same as a cold read (NIBBLER_PROMPT_K8=0)");
        expect(!std::filesystem::exists(f_plain), "the stored conversation was read whole and its file deleted");
        p3 = p2;
        p3.insert(p3.end(), r2gpu.ids.begin(), r2gpu.ids.end());
        const std::vector<int32_t> more = source_tokens(tok, 100, 5);
        p3.insert(p3.end(), more.begin(), more.end());
        const Got r3 = run(*e, p3, "ref", true, 8);
        expect(r3.ok && r3.cached == 0, std::format("turn 3 on the damaged file: read cold ({} cached)", r3.cached));
        expect(!std::filesystem::exists(f_ref), "the damaged file was deleted");
        close(e, "engine B");
    }
    expect(stored(dir).size() == 2, "the second stop stored the two conversations of engine B");
    std::printf("diskcache_tests: %lld checks, %lld failed\nRESULT %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails == 0 ? 0 : 1;
}
