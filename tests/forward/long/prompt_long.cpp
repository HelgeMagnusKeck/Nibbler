// prompt_long.cpp - prompt tok/s of the chunk path (Core::prompt) at long contexts, the measurement behind the QSA
// prompt work of M7 (the attention part grows with the context). One text of real tokens: chat/14's prompt and output,
// the 200 KB mix of tokenize_200kb.json, chat/13, 12, 11, repeated from the 200 KB mix when more is asked for.
//
//   prompt_long_tests [reps=R] n ...   tok/s of reading the first n tokens from position 0 (reset before each read),
//                                      median of R reads (default 1); default sizes 4096 32768 131072
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool load_mix(std::vector<int32_t>& out) {
    std::string text;
    if (!read_file(std::string(FP4_REPO_DIR) + "/tests/golden/basalt/tokenize_200kb.json", text)) return false;
    json::Document d;
    json::ParseOptions po;
    po.max_nodes = 1u << 24;
    if (!d.parse(text, po)) return false;
    for (const auto& v : d.root()["tokens"].items()) out.push_back(static_cast<int32_t>(v.as_int64()));
    return !out.empty();
}

}  // namespace

int main(int argc, char** argv) {
    int reps = 1;
    std::vector<int> ns;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("reps=", 0) == 0) reps = std::max(1, std::atoi(a.c_str() + 5));
        else ns.push_back(std::atoi(a.c_str()));
    }
    if (ns.empty()) ns = {4096, 32768, 131072};
    const int nmax = *std::max_element(ns.begin(), ns.end());

    std::vector<int32_t> seq, mix;
    Golden g;
    if (!load_golden("chat/14_document_12000", g) || !load_mix(mix)) {
        std::printf("ERROR: cannot read the golden texts\n");
        return 1;
    }
    seq = g.prompt;
    seq.insert(seq.end(), g.output.begin(), g.output.end());
    seq.insert(seq.end(), mix.begin(), mix.end());
    for (const char* name : {"chat/13_document_6000", "chat/12_document_3000", "chat/11_document_1500"}) {
        Golden h;
        if (!load_golden(name, h)) return std::printf("ERROR: cannot read %s\n", name), 1;
        seq.insert(seq.end(), h.prompt.begin(), h.prompt.end());
    }
    while (static_cast<int>(seq.size()) < nmax) seq.insert(seq.end(), mix.begin(), mix.end());

    engine::CoreOptions o;
    o.slots = 1;
    o.max_context = (nmax + 255) / 256 * 256 + 256;
    o.kv_gib = std::max(1.25, o.max_context * 21760.0 / (1u << 30) + 0.05);
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    std::printf("engine ready in %.2f s, prompt chunks up to %d rows, context %d, KV pool %.2f GiB\n", secs(t),
                core->prompt_chunk(), o.max_context, o.kv_gib);
    std::printf("prompt read through the chunk path (from position 0, reset before each read, median of %d):\n", reps);
    for (int n : ns) {
        std::vector<double> ts;
        for (int r = 0; r < reps; ++r) {
            if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            const auto t0 = Clock::now();
            if (!core->prompt(0, std::span<const int32_t>(seq.data(), static_cast<size_t>(n)), nullptr, &err))
                return std::printf("ERROR: %s\n", err.c_str()), 1;
            ts.push_back(secs(t0));
        }
        std::sort(ts.begin(), ts.end());
        const double s = ts[ts.size() / 2];
        std::printf("  %7d tokens: %9.1f ms  %7.0f tok/s  (best %.0f tok/s)\n", n, s * 1000, n / s, n / ts[0]);
        std::fflush(stdout);
    }
    std::printf("RESULT PASS\n");
    return 0;
}
