// repeat_tests.cpp - exact repeats (docs/LEVERS.md 84, src/engine README "Exact repeats"): through engine::Batch with the
// conversation cache, on a Core in the server's form (the served stage set with kv8, Key16, the 8-bit prompt path with
// r16 / hc2 / gdnc / a16, wide rounds 128, snap_stride 8192), a prompt sent again resumes from the end entry its first
// read left (P - 1 tokens cached, nothing read) and gives that read's tokens and state after the read (fingerprints:
// GDN, TAIL, KV, PLE ring, DFlash ring), greedy and sampled (match rule, a seed), and the no-cache read's tokens. Also:
// the prompt with its last id changed resumes there too and equals its own cold read; the prompt less its last id does
// not resume there. With the lever off (BatchConfig::repeat 0) a repeat resumes at the end of the last turn and reads
// the rest again, as before. Prints the time to the first token of every repeat, on and off. Loads the model: run
// through tools\gpu.ps1 (NIBBLER_MODELS set).
//
//   engine_repeat_tests [quick]   quick: the short prompt only
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/cache.h"
#include "src/engine/core.h"
#include "src/model/devdirs.h"
#include "src/text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Out {
    std::vector<int32_t> tokens;
    engine::BatchDone done;
    engine::Fingerprint fp;
    bool have_fp = false, ok = false;
    int first_round = -1;   // tokens the first round delivered
    int first_rows = 0;     // and its window rows
};

// One request through its own Batch (the cache is shared between calls; null: no cache, a cold read).
Out run(engine::Core& core, engine::ConvCache* cache, const std::vector<int32_t>& prompt, const engine::GenConfig& cfg,
        const std::string& salt, int repeat) {
    engine::BatchConfig bc;
    bc.slots = 1;
    bc.snap_stride = 8192;
    bc.repeat = repeat;
    engine::Batch batch(core, cache, bc);
    Out o;
    bool done = false;
    engine::BatchRequest r;
    r.prompt = prompt;
    r.cfg = cfg;
    r.salt = salt;
    r.tokens = [&](const engine::Round& rd) {
        if (o.first_round < 0) o.first_round = static_cast<int>(rd.tokens.size()), o.first_rows = rd.rows;
        o.tokens.insert(o.tokens.end(), rd.tokens.begin(), rd.tokens.end());
    };
    r.done = [&](const engine::BatchDone& d) { o.done = d, done = true; };
    r.prompt_read = [&](int slot) {
        std::string e;
        o.have_fp = core.fingerprint(slot, &o.fp, &e);
        if (!o.have_fp) std::printf("ERROR: fingerprint: %s\n", e.c_str());
    };
    batch.add(std::move(r));
    while (!done) {
        std::string err;
        if (!batch.step(&err)) {
            std::printf("ERROR: batch: %s\n", err.c_str());
            return o;
        }
    }
    if (o.done.finish == engine::kDoneError) std::printf("ERROR: request: %s\n", o.done.error.c_str());
    o.ok = o.done.finish != engine::kDoneError && o.have_fp;
    return o;
}

engine::GenConfig gen(bool sampled) {
    engine::GenConfig c;
    c.max_tokens = 24;
    c.spec = 0;   // sampled: sample-and-match, so a seed repeats the text whatever the round boundaries
    if (sampled) c.sampling.temperature = 0.8f, c.sampling.top_k = 20, c.sampling.top_p = 0.95f, c.sampling.seed = 7;
    return c;
}

std::string fp_str(const engine::Fingerprint& f) {
    return std::format("pos {} gdn {:016x} tail {:016x} kv {:016x} ring {:016x} draft {:016x}", f.pos, f.gdn, f.tail, f.kv,
                       f.ring, f.draft);
}

}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "quick";
    std::vector<std::string> names = {"chat/03_code_python", "agent/07_high_call", "chat/11_document_1500",
                                      "chat/13_document_6000"};
    if (quick) names.resize(1);
    std::vector<std::vector<int32_t>> prompts;
    for (const std::string& n : names) {   // the prompts only (agent goldens have no "output" for load_golden)
        std::string text;
        json::Document d;
        json::ParseOptions po;
        po.max_nodes = 1u << 24;
        std::vector<int32_t> ids;
        if (read_file(std::string(FP4_REPO_DIR) + "/tests/golden/basalt/" + n + ".json", text) && d.parse(text, po))
            for (const auto& v : d.root()["prompt"]["token_ids"].items()) ids.push_back(static_cast<int32_t>(v.as_int64()));
        if (ids.empty()) return std::printf("ERROR: cannot read %s\n", n.c_str()), 1;
        prompts.push_back(std::move(ids));
    }
    // the server's form (src/engine/engine.cpp core_options) with test hooks for the fingerprints
    engine::CoreOptions o;
    o.slots = 2;
    o.max_context = 16384;
    o.kv_gib = 1.5;
    o.snapshots = 48;   // room for every conversation of a pass: a full pool keeps end entries only where they are cheap
    o.snap_stride = 8192;
    o.test_hooks = true;
    o.chunk_parts = true;
    o.multi_draft = true;
    o.verbose = false;
    o.stage2 = static_cast<int>(engine::serve_stage2() | engine::kStageKv8);
    o.qsa_key16 = 1;
    o.prompt_r16 = o.prompt_hc2 = o.prompt_gdnc = o.prompt_a16 = 1;
    o.wide = 128;
    std::string err;
    text::Tokenizer tokenizer;
    if (!tokenizer.load(::fp4::model::dev_model_dir(), &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
    engine::Core::pin_launch_thread();
    const auto t0 = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    std::printf("engine ready in %.1f s: %s%s, %d snapshots of %.1f MiB\n", ms_since(t0) / 1000,
                engine::stage_name(core->stage2()).c_str(), core->prompt_k8() ? ", prompt_k8" : "", core->snapshot_count(),
                core->snapshot_bytes() / 1048576.0);
    Checks ck;
    std::vector<double> on_ms, off_ms;
    for (int pass = 0; pass < 2; ++pass) {
        const int repeat = pass == 0 ? 1 : 0;
        std::printf("pass %d: exact repeats %s\n", pass + 1, repeat ? "on" : "off (BatchConfig::repeat 0)");
        auto cache = std::make_unique<engine::ConvCache>(*core);
        for (size_t k = 0; k < prompts.size(); ++k) {
            const std::vector<int32_t>& p = prompts[k];
            const int P = static_cast<int>(p.size());
            const std::string salt = std::format("repeat-{}-{}", pass, k);   // no prompt resumes another's conversation
            std::printf("%s (%d tokens%s):\n", names[k].c_str(), P, P >= 4096 ? ", the 8-bit prompt path" : "");
            const Out cold = run(*core, nullptr, p, gen(false), {}, repeat);
            const Out first = run(*core, cache.get(), p, gen(false), salt, repeat);
            if (!cold.ok || !first.ok) return 1;
            {
                const engine::ConvCache::Stats st = cache->stats();
                std::printf("  (pool: %d of %d entries in use, %d conversations; end entries taken %lld, skipped %lld, no entry %lld)\n",
                            st.snapshots_used, st.snapshots, st.conversations, static_cast<long long>(st.ends_taken),
                            static_cast<long long>(st.ends_skipped), static_cast<long long>(st.ends_no_entry));
            }
            std::printf("  cold, no cache      %2zu tokens, ttft %6.1f ms\n", cold.tokens.size(), cold.done.ttft_ms);
            std::printf("  first, cache        %2zu tokens, ttft %6.1f ms, cached %d; tokens %s, state %s (no-cache read)\n",
                        first.tokens.size(), first.done.ttft_ms, first.done.cached, first.tokens == cold.tokens ? "equal" : "DIFFER",
                        first.fp == cold.fp ? "equal" : "DIFFERS");
            ck.expect(first.done.cached == 0, "%s: the first read found %d tokens cached", names[k].c_str(), first.done.cached);
            ck.expect(first.tokens == cold.tokens && first.fp == cold.fp, "%s: the first read with the cache differs from the "
                      "read without it", names[k].c_str());
            for (int rep = 0; rep < 2; ++rep) {
                const Out r = run(*core, cache.get(), p, gen(false), salt, repeat);
                if (!r.ok) return 1;
                const bool tok = r.tokens == first.tokens, st = r.fp == first.fp;
                std::printf("  repeat %d, greedy    %2zu tokens, ttft %6.1f ms, cached %d, prompt_ms %.1f, first round %d rows / %d "
                            "tokens; tokens %s, state %s\n", rep + 1, r.tokens.size(), r.done.ttft_ms, r.done.cached, r.done.prompt_ms,
                            r.first_rows, r.first_round, tok ? "equal" : "DIFFER", st ? "equal" : "DIFFERS");
                (repeat ? on_ms : off_ms).push_back(r.done.ttft_ms);
                if (repeat) {
                    if (!st) std::printf("      first  %s\n      repeat %s\n", fp_str(first.fp).c_str(), fp_str(r.fp).c_str());
                    ck.expect(r.done.cached == P - 1, "%s: repeat %d cached %d, expected %d", names[k].c_str(), rep + 1,
                              r.done.cached, P - 1);
                    ck.expect(tok, "%s: repeat %d: other tokens than the first read", names[k].c_str(), rep + 1);
                    ck.expect(st, "%s: repeat %d: other state after the read", names[k].c_str(), rep + 1);
                } else {
                    // as before the lever: the end of the last turn, the rest read again (the 4-bit windows: the same bits
                    // as the read only below prompt_k8_min, "prompt_k8" in the README)
                    ck.expect(r.done.cached > 0 && r.done.cached < P - 1, "%s: lever off, repeat %d cached %d (0 < c < %d)",
                              names[k].c_str(), rep + 1, r.done.cached, P - 1);
                    if (P < 4096) ck.expect(tok, "%s: lever off, repeat %d: other tokens", names[k].c_str(), rep + 1);
                }
            }
            if (!repeat) continue;
            // sampled with a seed: cold, then from the end entry the greedy read left (twice)
            const Out sc = run(*core, nullptr, p, gen(true), {}, repeat);
            if (!sc.ok) return 1;
            for (int rep = 0; rep < 2; ++rep) {
                const Out r = run(*core, cache.get(), p, gen(true), salt, repeat);
                if (!r.ok) return 1;
                std::printf("  repeat %d, sampled   %2zu tokens, ttft %6.1f ms, cached %d; tokens %s (sampled cold read)\n", rep + 1,
                            r.tokens.size(), r.done.ttft_ms, r.done.cached, r.tokens == sc.tokens ? "equal" : "DIFFER");
                ck.expect(r.done.cached == P - 1, "%s: sampled repeat cached %d", names[k].c_str(), r.done.cached);
                ck.expect(r.tokens == sc.tokens, "%s: sampled repeat %d: other tokens than the cold read", names[k].c_str(), rep + 1);
            }
            if (k != 0) continue;
            // the last id changed: the same P - 1 tokens, so it resumes from the end entry; equal to its own cold read
            std::vector<int32_t> q = p;
            q.back() = 198;
            const Out qc = run(*core, nullptr, q, gen(false), {}, repeat);
            const Out qr = run(*core, cache.get(), q, gen(false), salt, repeat);
            if (!qc.ok || !qr.ok) return 1;
            std::printf("  last id changed     %2zu tokens, cached %d; tokens %s, state %s (its cold read)\n", qr.tokens.size(),
                        qr.done.cached, qr.tokens == qc.tokens ? "equal" : "DIFFER", qr.fp == qc.fp ? "equal" : "DIFFERS");
            ck.expect(qr.done.cached == P - 1, "last id changed: cached %d, expected %d", qr.done.cached, P - 1);
            ck.expect(qr.tokens == qc.tokens && qr.fp == qc.fp, "last id changed: other tokens or state than its cold read");
            // the prompt less its last id: the end entry lies past what it may resume from
            const std::vector<int32_t> s(p.begin(), p.end() - 1);
            const Out sc2 = run(*core, nullptr, s, gen(false), {}, repeat);
            const Out sr = run(*core, cache.get(), s, gen(false), salt, repeat);
            if (!sc2.ok || !sr.ok) return 1;
            std::printf("  last id dropped     %2zu tokens, cached %d; tokens %s, state %s (its cold read)\n", sr.tokens.size(),
                        sr.done.cached, sr.tokens == sc2.tokens ? "equal" : "DIFFER", sr.fp == sc2.fp ? "equal" : "DIFFERS");
            ck.expect(sr.done.cached < P - 2, "last id dropped: cached %d, expected below %d", sr.done.cached, P - 2);
            ck.expect(sr.tokens == sc2.tokens && sr.fp == sc2.fp, "last id dropped: other tokens or state than its cold read");
            // a second turn that asks for a 64-token reply again, its first 16 tokens already written: the lookup drafts
            // the rest in the first round (a match of 16+ tokens), a window of more rows than the DFlash ring's 17 spare
            // cells, so the ring is copied before that round
            engine::GenConfig g64 = gen(false);
            g64.max_tokens = 64;
            const Out r64 = run(*core, nullptr, p, g64, {}, repeat);
            if (!r64.ok) return 1;
            if (r64.tokens.size() >= 32) {
                std::vector<int32_t> w = p, tail;
                w.insert(w.end(), r64.tokens.begin(), r64.tokens.end());
                tokenizer.encode_with_special("<|im_end|>\n<|im_start|>user\nRepeat your previous answer exactly, word for word."
                                              "<|im_end|>\n<|im_start|>assistant\n<think></think>", tail);
                w.insert(w.end(), tail.begin(), tail.end());
                w.insert(w.end(), r64.tokens.begin(), r64.tokens.begin() + 16);
                const std::string wsalt = salt + "-wide";
                const Out wc = run(*core, nullptr, w, gen(false), {}, repeat);
                const Out wf = run(*core, cache.get(), w, gen(false), wsalt, repeat);
                const Out wr = run(*core, cache.get(), w, gen(false), wsalt, repeat);
                if (!wc.ok || !wf.ok || !wr.ok) return 1;
                std::printf("  copied first round  first round %d rows, %d tokens (repeat %d, %d); repeat cached %d of %zu, ttft %.1f "
                            "ms; tokens %s, state %s\n", wf.first_rows, wf.first_round, wr.first_rows, wr.first_round, wr.done.cached,
                            w.size(), wr.done.ttft_ms,
                            wr.tokens == wf.tokens && wf.tokens == wc.tokens ? "equal" : "DIFFER", wr.fp == wf.fp ? "equal" : "DIFFERS");
                ck.expect(wr.done.cached == static_cast<int>(w.size()) - 1, "wide first round: repeat cached %d", wr.done.cached);
                ck.expect(wr.tokens == wf.tokens && wf.tokens == wc.tokens, "wide first round: other tokens");
                ck.expect(wr.fp == wf.fp, "wide first round: other state after the read");
            }
        }
        const engine::ConvCache::Stats st = cache->stats();
        std::printf("  cache: %lld hits, %lld evictions, end entries taken %lld, used %lld, skipped %lld, no entry %lld, "
                    "dropped %lld\n", static_cast<long long>(st.hits), static_cast<long long>(st.evictions),
                    static_cast<long long>(st.ends_taken), static_cast<long long>(st.ends_used),
                    static_cast<long long>(st.ends_skipped), static_cast<long long>(st.ends_no_entry),
                    static_cast<long long>(st.ends_dropped));
        if (repeat) {
            ck.expect(st.ends_taken >= static_cast<long long>(prompts.size()), "only %lld end entries taken", static_cast<long long>(st.ends_taken));
            ck.expect(st.ends_skipped == 0 && st.ends_no_entry == 0, "%lld end saves skipped, %lld without an entry",
                      static_cast<long long>(st.ends_skipped), static_cast<long long>(st.ends_no_entry));
        }
        else ck.expect(st.ends_taken == 0 && st.ends_used == 0, "lever off: end entries taken or used");
        cache->make_room(1 << 30);   // every conversation back to the core before the next pass's cache
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
    };
    std::printf("time to the first token of a greedy repeat, median of %zu: on %.1f ms, off %.1f ms\n", on_ms.size(),
                median(on_ms), median(off_ms));
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}
