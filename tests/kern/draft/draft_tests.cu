// draft_tests.cu - kern_draft_tests: the drafter's kernels (src/kern/draft) on the real drafter weights, the target's
// lm_head and embedding, against tools/ref/drafter_ref.py in engine mode (fixture data/draft_cases.bin, made from
// real target taps of tests/golden/basalt/chat/03_code_python by `drafter_ref.py fixture`).
//   kern_draft_tests [all|check|wide|speed|speed4]   (wide: only the 8/16-slot identity checks; speed4: only the
//   NVFP4 drafter with the screen)
//   kern_draft_tests rows|rowspeed [shape]   draft_prod_rows (rows.cu) on random NVFP4 matrices of the drafter's shapes:
//   bits vs prod() and speed vs prod_rows (rowspeed: speed only; shape: only the shapes whose name holds it, e.g. gate);
//   the screens also draft_screen_rows, tiles vs staged rows (lever 20h);
//   needs no model files
//   kern_draft_tests hotsel   the hot selection against a CPU sort, and its speed; needs no model files
//   kern_draft_tests hot [N]   the hot vocabulary of N ids (default 98304; the engine: 131072) and its script groups:
//   candidates, whole rounds against the forms before, rings with other groups each, speeds
//   kern_draft_tests many [N]   lever 20f: whole rounds at 9..16 slots with g_draft_many 0 and -1 bit for bit (hot
//   screen of N ids, default 131072, and of 16,384), then both forms' speeds A B B A in one process
//   kern_draft_tests dump <file>   round outputs of fixed cases for every drafter form, to compare two builds' bits
//   kern_draft_tests commit|commitspeed|windowspeed   lever 68b / 68d: the many-row commit against 32-row commits bit
//   for bit, also as a many-row window commits (with ring_end); commitspeed: the speed of both, windowspeed: only the
//   window commit's
#include "src/model/devdirs.h"
#include "src/kern/draft/draft.h"
#include "tests/kern/fixture.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace fp4;
using namespace fp4::kern;
using fix::Checks;

namespace {

const std::string kDrafterPath = ::fp4::model::dev_drafter_dir() + "/model.safetensors";
const char* kDrafterFile = kDrafterPath.c_str();

struct DTensor {
    uint64_t bytes = 0, offset = 0;
};
std::map<std::string, DTensor> drafter_index() {
    std::map<std::string, DTensor> idx;
    FILE* f = std::fopen(FP4_REPO_DIR "/docs/spec/tensors-drafter.tsv", "rb");
    if (!f) return idx;
    char line[1024];
    while (std::fgets(line, sizeof line, f)) {
        char* cols[6];
        int n = 0;
        for (char* p = line; n < 6;) {
            cols[n++] = p;
            char* tab = std::strchr(p, '\t');
            if (!tab) break;
            *tab = 0;
            p = tab + 1;
        }
        if (n < 6 || std::strcmp(cols[0], "name") == 0) continue;
        idx[cols[0]] = DTensor{std::strtoull(cols[3], nullptr, 10), std::strtoull(cols[5], nullptr, 10)};
    }
    std::fclose(f);
    return idx;
}

bool read_file(const char* path, uint64_t off, uint64_t bytes, void* dst) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
#ifdef _MSC_VER
    bool ok = _fseeki64(f, (long long)off, SEEK_SET) == 0 && std::fread(dst, 1, bytes, f) == bytes;
#else   // glibc: fseeko with its 64-bit off_t
    bool ok = fseeko(f, (off_t)off, SEEK_SET) == 0 && std::fread(dst, 1, bytes, f) == bytes;
#endif
    std::fclose(f);
    return ok;
}

struct Loaded {
    DraftWeights w{};
    uint8_t* dev = nullptr;     // drafter from fc to the end (device)
    uint8_t* sel = nullptr;     // codebooks (mapped host)
    uint16_t* hp = nullptr;     // hidden_projection (device)
    uint16_t* lm = nullptr;     // lm_head (device)
    uint16_t* emb = nullptr;    // embedding (mapped host)
};

bool load(Loaded& L) {
    auto idx = drafter_index();
    if (idx.empty()) return false;
    const uint64_t dev0 = idx["fc.weight"].offset, end = idx["norm.weight"].offset + idx["norm.weight"].bytes;
    const uint64_t sel0 = idx["candidate_selector.predecessor_codebook"].offset;
    const uint64_t sel1 = idx["candidate_selector.successor_codebook"].offset + idx["candidate_selector.successor_codebook"].bytes;
    std::vector<uint8_t> buf(end - dev0);
    if (!read_file(kDrafterFile, dev0, buf.size(), buf.data())) return false;
    CK(cudaMalloc(&L.dev, buf.size()));
    CK(cudaMemcpy(L.dev, buf.data(), buf.size(), cudaMemcpyHostToDevice));
    CK(cudaHostAlloc(&L.sel, sel1 - sel0, cudaHostAllocMapped));
    if (!read_file(kDrafterFile, sel0, sel1 - sel0, L.sel)) return false;
    const DTensor hpt = idx["candidate_selector.hidden_projection.weight"];
    std::vector<uint8_t> hb(hpt.bytes);
    if (!read_file(kDrafterFile, hpt.offset, hpt.bytes, hb.data())) return false;
    CK(cudaMalloc(&L.hp, hb.size()));
    CK(cudaMemcpy(L.hp, hb.data(), hb.size(), cudaMemcpyHostToDevice));
    auto D = [&](const std::string& n) -> const uint16_t* {
        auto it = idx.find(n);
        if (it == idx.end()) {
            std::fprintf(stderr, "no drafter tensor %s\n", n.c_str());
            std::exit(1);
        }
        return reinterpret_cast<const uint16_t*>(L.dev + (it->second.offset - dev0));
    };
    auto S = [&](const std::string& n) -> const uint16_t* {
        uint16_t* dp = nullptr;
        CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dp), L.sel + (idx[n].offset - sel0), 0));
        return dp;
    };
    L.w.fc = D("fc.weight");
    L.w.hidden_norm = D("hidden_norm.weight");
    for (int l = 0; l < kDraftLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& y = L.w.layer[l];
        y.input_norm = D(p + "input_layernorm.weight");
        y.attn_conv_base = D(p + "attention_conv.base_kernel");
        y.attn_conv_proj = D(p + "attention_conv.kernel_projection.weight");
        y.q_proj = D(p + "self_attn.q_proj.weight");
        y.k_proj = D(p + "self_attn.k_proj.weight");
        y.v_proj = D(p + "self_attn.v_proj.weight");
        y.q_norm = D(p + "self_attn.q_norm.weight");
        y.k_norm = D(p + "self_attn.k_norm.weight");
        y.o_proj = D(p + "self_attn.o_proj.weight");
        y.post_norm = D(p + "post_attention_layernorm.weight");
        y.mlp_conv_base = D(p + "mlp_conv.base_kernel");
        y.mlp_conv_proj = D(p + "mlp_conv.kernel_projection.weight");
        y.gate_proj = D(p + "mlp.gate_proj.weight");
        y.up_proj = D(p + "mlp.up_proj.weight");
        y.down_proj = D(p + "mlp.down_proj.weight");
    }
    L.w.norm = D("norm.weight");
    L.w.hidden_proj = L.hp;
    L.w.pred_codebook = S("candidate_selector.predecessor_codebook");
    L.w.succ_codebook = S("candidate_selector.successor_codebook");
    {
        auto lm = fix::read_tensor("lm_head.weight");
        CK(cudaMalloc(&L.lm, lm.size()));
        CK(cudaMemcpy(L.lm, lm.data(), lm.size(), cudaMemcpyHostToDevice));
        L.w.lm_head = L.lm;
    }
    {
        fix::TensorLoc loc;
        if (!fix::find_tensor("model.language_model.embed_tokens.weight", loc)) return false;
        CK(cudaHostAlloc(&L.emb, loc.bytes, cudaHostAllocMapped));
        if (!fix::read_range(loc.file, loc.offset, loc.bytes, L.emb)) return false;
        uint16_t* dp = nullptr;
        CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dp), L.emb, 0));
        L.w.embed = dp;
    }
    // The weights came through cudaMemcpy from pageable memory: it may return before the bytes are in device memory,
    // and the kernels' stream (non-blocking) does not wait for the default stream. So wait here, once.
    CK(cudaDeviceSynchronize());
    return true;
}

float bfv(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Relative RMS difference of n values.
double rel_rms(const float* got, const float* want, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - want[i];
        num += d * d;
        den += double(want[i]) * want[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

struct Gpu {
    DraftModel m;
    DraftRings rings;
    void* scratch = nullptr;
    // Non-blocking: not ordered with the default stream, where plain cudaMemcpy and cudaMemset run. Everything a
    // kernel on st reads is therefore written on st too (cudaMemcpyAsync / cudaMemsetAsync), and st is synchronized
    // before the host buffer of such a copy changes or goes away.
    cudaStream_t st = nullptr;
    // small device tables
    DraftSlot* slots = nullptr;
    DraftCommitRow* crows = nullptr;
    int* ring_end = nullptr;
    int* n_live = nullptr;
    int* groups_on = nullptr;   // [4 rings] DraftModel::groups_on of the tests with script groups
    float* taps = nullptr;      // [32][10240]
    DraftOut out{};
};

// The script groups each ring's rows draw from (G.m on the screen in groups).
void set_groups(Gpu& G, std::initializer_list<int> on) {
    CK(cudaMemcpyAsync(G.groups_on, on.begin(), on.size() * 4, cudaMemcpyHostToDevice, G.st));
    CK(cudaStreamSynchronize(G.st));
    G.m.groups_on = G.groups_on;
}
// The ids of a screen's script group 0, ascending.
std::vector<int> core_ids(const DraftModel& m) {
    std::vector<int> ids(size_t(m.group_end[0]) * 128);
    CK(cudaMemcpy(ids.data(), m.hot, ids.size() * 4, cudaMemcpyDeviceToHost));
    return ids;
}
constexpr int kAllGroups = (1 << kDraftGroups) - 1;

void commit_rows(Gpu& G, const float* taps_host, int ldt_host, const int* pos, int ring, int n, const int* ring_end_host,
                 int group) {
    // n rows in groups of `group`: taps of row i are taps_host + i * ldt_host
    for (int i0 = 0; i0 < n; i0 += group) {
        const int k = std::min(group, n - i0);
        std::vector<DraftCommitRow> rows(k);
        for (int i = 0; i < k; ++i) rows[i] = {ring, pos[i0 + i]};
        CK(cudaMemcpyAsync(G.crows, rows.data(), k * sizeof(DraftCommitRow), cudaMemcpyHostToDevice, G.st));
        for (int i = 0; i < k; ++i)
            CK(cudaMemcpyAsync(G.taps + size_t(i) * kDraftTapWidth, taps_host + size_t(i0 + i) * ldt_host,
                               kDraftTapWidth * 4, cudaMemcpyHostToDevice, G.st));
        if (ring_end_host) CK(cudaMemcpyAsync(G.ring_end, ring_end_host, 4 * G.rings.count, cudaMemcpyHostToDevice, G.st));
        CK(draft_commit(G.m, G.rings, G.taps, kDraftTapWidth, G.crows, k, nullptr, ring_end_host ? G.ring_end : nullptr,
                        G.scratch, G.st));
        CK(cudaStreamSynchronize(G.st));
    }
}

struct RoundResult {
    std::vector<float> h, un, g, path, q;
    std::vector<int> cand, drafts;
};
RoundResult run_round(Gpu& G, const std::vector<DraftSlot>& sl, int ncap = 0, int live = -1) {
    if (ncap == 0) ncap = int(sl.size());
    CK(cudaMemcpyAsync(G.slots, sl.data(), sl.size() * sizeof(DraftSlot), cudaMemcpyHostToDevice, G.st));
    if (live >= 0) CK(cudaMemcpyAsync(G.n_live, &live, 4, cudaMemcpyHostToDevice, G.st));
    CK(draft_round(G.m, G.rings, G.slots, ncap, live >= 0 ? G.n_live : nullptr, G.out, G.scratch, G.st));
    CK(cudaStreamSynchronize(G.st));
    const int n = live >= 0 ? live : ncap;
    const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
    RoundResult r;
    r.h = fix::to_host(d.h, size_t(n) * 8 * kDraftHidden);
    r.cand = fix::to_host(d.cand, size_t(n) * 7 * 16);
    r.un = fix::to_host(d.un, size_t(n) * 7 * 16);
    r.g = fix::to_host(d.g, size_t(n) * 7 * 256);
    r.path = fix::to_host(d.path, size_t(n) * 7 * 16);
    r.drafts = fix::to_host(G.out.drafts, size_t(n) * 7);
    r.q = fix::to_host(G.out.q, size_t(n) * 7);
    return r;
}

bool same_bits(const RoundResult& a, size_t sa, const RoundResult& b, size_t sb) {
    auto eqf = [](const std::vector<float>& x, size_t ox, const std::vector<float>& y, size_t oy, size_t n) {
        return std::memcmp(x.data() + ox * n, y.data() + oy * n, n * 4) == 0;
    };
    auto eqi = [](const std::vector<int>& x, size_t ox, const std::vector<int>& y, size_t oy, size_t n) {
        return std::memcmp(x.data() + ox * n, y.data() + oy * n, n * 4) == 0;
    };
    return eqf(a.h, sa, b.h, sb, 8 * 2048) && eqi(a.cand, sa, b.cand, sb, 112) && eqf(a.un, sa, b.un, sb, 112) &&
           eqf(a.g, sa, b.g, sb, 7 * 256) && eqf(a.path, sa, b.path, sb, 112) && eqi(a.drafts, sa, b.drafts, sb, 7) &&
           eqf(a.q, sa, b.q, sb, 7);
}

// Compares a round's slot s with the reference case `pre` slot j. Bound on h: the tensor-core products truncate
// (about 1e-5 of sum |p| per product) and five multiplicative layers amplify that to the size of a rounding change:
// on the real cases the GPU is 0.3-0.8 % of h from the engine-mode reference, while the reference's own engine and
// exact modes are 0.56-0.69 % apart. `bound` is 2e-2 for real taps; made-up context amplifies 10-30x more (spec 4.10).
void compare_case(Checks& ck, const fix::Fixture& fx, const std::string& pre, int j, const RoundResult& r, int s,
                  double bound) {
    const float* h = fx.get(pre + "_h").as<float>() + size_t(j) * 8 * 2048;
    double worst = 0;
    for (int i = 0; i < 8; ++i) worst = std::max(worst, rel_rms(r.h.data() + (size_t(s) * 8 + i) * 2048, h + i * 2048, 2048));
    ck.check(worst < bound, "%s[%d]: h rows 0..7 rel. RMS diff to the reference, largest %.2e (bound %.0e)", pre.c_str(), j,
             worst, bound);
    const int* cand = fx.get(pre + "_cand").as<int>() + size_t(j) * 112;
    const float* un = fx.get(pre + "_un").as<float>() + size_t(j) * 112;
    // Candidate sets may differ only at the border: an id in one list and not in the other must lie within `tol` of
    // the other list's 16th value. Values of common ids within tol of each other.
    const double tol = 50 * bound;
    int same_lists = 0, same_sets = 0, border_bad = 0;
    double unerr = 0;
    for (int e = 0; e < 7; ++e) {
        const int* a = r.cand.data() + (size_t(s) * 7 + e) * 16;
        const float* av = r.un.data() + (size_t(s) * 7 + e) * 16;
        const int* b = cand + e * 16;
        const float* bv = un + e * 16;
        same_lists += std::memcmp(a, b, 64) == 0;
        int common = 0;
        for (int c = 0; c < 16; ++c) {
            const int* fb = std::find(b, b + 16, a[c]);
            if (fb != b + 16) {
                ++common;
                unerr = std::max(unerr, double(std::fabs(av[c] - bv[fb - b])));
            } else if (av[c] > bv[15] + tol) {
                ++border_bad;
            }
            if (std::find(a, a + 16, b[c]) == a + 16 && bv[c] > av[15] + tol) ++border_bad;
        }
        same_sets += common == 16;
    }
    const float* g = fx.get(pre + "_g").as<float>() + size_t(j) * 7 * 256;
    const double gerr = rel_rms(r.g.data() + size_t(s) * 7 * 256, g, 7 * 256);
    ck.check(border_bad == 0 && unerr < tol && gerr < bound,
             "%s[%d]: candidates: same list %d/7, same set %d/7, others only at the border (%d not); head values of common "
             "ids max |diff| %.1e (bound %.1e); g rel. %.1e", pre.c_str(), j, same_lists, same_sets, border_bad, unerr, tol,
             gerr);
    const int* dr = fx.get(pre + "_drafts").as<int>() + size_t(j) * 7;
    const float* path = fx.get(pre + "_path").as<float>() + size_t(j) * 112;
    // drafts equal up to the first slot where the reference's best and second-best path scores are closer than the
    // engine/reference difference can explain
    int agree = 0;
    bool explained = true;
    for (int e = 0; e < 7; ++e) {
        if (r.drafts[size_t(s) * 7 + e] == dr[e]) {
            ++agree;
            continue;
        }
        float b1 = -1e30f, b2 = -1e30f;
        for (int c = 0; c < 16; ++c) {
            const float v = path[e * 16 + c];
            if (v > b1) b2 = b1, b1 = v;
            else if (v > b2) b2 = v;
        }
        explained = b1 - b2 < tol;   // the reference's best and second-best path scores are a near tie
        break;
    }
    std::string got, want;
    for (int e = 0; e < 7; ++e) got += std::to_string(r.drafts[size_t(s) * 7 + e]) + " ", want += std::to_string(dr[e]) + " ";
    ck.check(agree == 7 || explained, "%s[%d]: drafts %s(reference %s): %d/7 equal%s", pre.c_str(), j, got.c_str(),
             want.c_str(), agree, agree == 7 ? "" : ", first difference at a near tie");
}

int run_checks(Gpu& G, const fix::Fixture& fx, Checks& ck) {
    // RoPE table
    {
        const float* th = fx.get("theta").as<float>();
        ck.check(std::memcmp(th, G.m.theta, 256) == 0, "RoPE theta table equals the reference's (64 values, bits)");
    }
    const auto& taps = fx.get("taps");
    const int T = int(taps.dims[0]);
    const float* tp = taps.as<float>();
    const int* ids = fx.get("ids").as<int>();
    std::vector<int> pos(4096);
    for (int i = 0; i < 4096; ++i) pos[i] = i;

    // ---- commit, real taps: ring 0, groups of 32
    CK(draft_rings_clear(G.rings, -1, G.st));
    commit_rows(G, tp, kDraftTapWidth, pos.data(), 0, T, nullptr, 32);
    {
        std::vector<uint16_t> kv = fix::to_host(G.rings.kv, kDraftRingKvBytes / 2);
        std::vector<int> tag = fix::to_host(G.rings.tag, kDraftRingCells);
        const uint16_t* K = fx.get("K").as<uint16_t>();
        const uint16_t* Vv = fx.get("V").as<uint16_t>();
        // A cell may differ from the reference by one BF16 step of the larger of the two values (a rounding boundary
        // between the truncating f32 product and the float64 one), or, for values near zero, by the product's own
        // error: 1e-3 of the head's RMS.
        size_t exact = 0, total = 0, near = 0, bad = 0;
        double worst = 0;
        int tags_ok = 0;
        for (int t = 0; t < T; ++t) {
            tags_ok += tag[t] == t;
            for (int l = 0; l < 5; ++l)
                for (int kvi = 0; kvi < 2; ++kvi)
                    for (int g = 0; g < 2; ++g) {
                        const uint16_t* gr = kv.data() + (size_t(l) * kDraftRingCells + t) * 512 + kvi * 256 + g * 128;
                        const uint16_t* wr = (kvi ? Vv : K) + (size_t(t) * 5 + l) * 256 + g * 128;
                        double ss = 0;
                        for (int e = 0; e < 128; ++e) ss += double(bfv(wr[e])) * bfv(wr[e]);
                        const double rms = std::sqrt(ss / 128);
                        for (int e = 0; e < 128; ++e) {
                            ++total;
                            if (gr[e] == wr[e]) {
                                ++exact;
                                continue;
                            }
                            const double gv = bfv(gr[e]), wv = bfv(wr[e]), d = std::fabs(gv - wv);
                            const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(gv), std::fabs(wv))) - 7);
                            worst = std::max(worst, d / rms);
                            if (d <= step * 1.0000001) ++near;
                            else if (d <= 1e-3 * rms) ++near;
                            else ++bad;
                        }
                    }
        }
        ck.check(tags_ok == T, "commit of %d real positions (groups of 32): tags %d/%d", T, tags_ok, T);
        ck.check(bad == 0,
                 "ring cells against the reference (BF16): %zu of %zu bit-equal, %zu one BF16 step or < 1e-3 of the head "
                 "RMS apart, %zu further; largest diff %.1e of the head RMS",
                 exact, total, near, bad, worst);
        const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
        const int last0 = (T - 1) / 32 * 32;
        auto c = fix::to_host(d.commit_c, size_t(T - last0) * 2048);
        const float* cw = fx.get("c").as<float>() + size_t(last0) * 2048;
        ck.check(rel_rms(c.data(), cw, c.size()) < 1e-4, "commit c (after hidden_norm) of positions %d..%d: rel. RMS %.1e",
                 last0, T - 1, rel_rms(c.data(), cw, c.size()));
    }
    // ---- commit groupings give the same cells: ring 1 with groups of 1, 5 and 32 against ring 0
    {
        std::vector<int> part(T);
        for (int i = 0; i < T; ++i) part[i] = i;
        commit_rows(G, tp, kDraftTapWidth, part.data(), 1, 37, nullptr, 1);
        commit_rows(G, tp + size_t(37) * kDraftTapWidth, kDraftTapWidth, part.data() + 37, 1, 50, nullptr, 5);
        commit_rows(G, tp + size_t(87) * kDraftTapWidth, kDraftTapWidth, part.data() + 87, 1, T - 87, nullptr, 32);
        std::vector<uint16_t> kv = fix::to_host(G.rings.kv, 2 * kDraftRingKvBytes / 2);
        size_t diff = 0;
        for (int l = 0; l < 5; ++l)
            diff += std::memcmp(kv.data() + size_t(l) * kDraftRingCells * 512,
                                kv.data() + kDraftRingKvBytes / 2 + size_t(l) * kDraftRingCells * 512, size_t(T) * 1024) != 0;
        ck.check(diff == 0, "commit in groups of 1, 5, 32 gives the same cells as groups of 32: %zu layers differ", diff);
    }
    // ---- keep rule: positions 200..207 into ring 3 with ring_end 203: only 200..202 are written
    {
        std::vector<int> ends = {1 << 30, 1 << 30, 1 << 30, 203};
        std::vector<int> p8 = {200, 201, 202, 203, 204, 205, 206, 207};
        commit_rows(G, tp, kDraftTapWidth, p8.data(), 3, 8, ends.data(), 8);
        std::vector<int> tag = fix::to_host(G.rings.tag + 3 * kDraftRingCells, kDraftRingCells);
        bool ok = true;
        for (int t = 200; t < 208; ++t) ok &= tag[t] == (t < 203 ? t : -1);
        ck.check(ok, "commit with ring_end = 203 writes positions 200..202 and leaves 203..207 untouched");
        CK(draft_rings_clear(G.rings, 3, G.st));
    }

    // ---- block, real taps: 4 slots at p = 63, 64, 100, 157 in one pass, ring 0
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    std::vector<DraftSlot> real(4);
    for (int j = 0; j < 4; ++j) real[j] = {0, ranc[j], rpos[j], 0};
    const RoundResult R4 = run_round(G, real);
    {
        const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
        auto a1 = fix::to_host(d.l0_a1, size_t(32) * 2048);
        auto q = fix::to_host(d.l0_q, size_t(32) * 2048);
        auto att = fix::to_host(d.l0_att, size_t(32) * 2048);
        ck.check(rel_rms(a1.data(), fx.get("real_l0_a1").as<float>(), a1.size()) < 1e-4 &&
                     rel_rms(q.data(), fx.get("real_l0_Q").as<float>(), q.size()) < 1e-4 &&
                     rel_rms(att.data(), fx.get("real_l0_att").as<float>(), att.size()) < 1e-4,
                 "layer 0 of the 4 real blocks: a' %.1e, Q %.1e, att %.1e (rel. RMS)",
                 rel_rms(a1.data(), fx.get("real_l0_a1").as<float>(), a1.size()),
                 rel_rms(q.data(), fx.get("real_l0_Q").as<float>(), q.size()),
                 rel_rms(att.data(), fx.get("real_l0_att").as<float>(), att.size()));
    }
    for (int j = 0; j < 4; ++j) compare_case(ck, fx, "real", j, R4, j, 2e-2);
    {
        int keep = 0, all = 0;
        for (int j = 0; j < 4; ++j) {
            const int p = rpos[j];
            for (int e = 0; e < 7 && p + 1 + e < T + 1; ++e) {
                ++all;
                if (R4.drafts[j * 7 + e] != ids[p + 1 + e]) break;
                ++keep;
            }
        }
        std::printf("info: real blocks: %d leading drafts equal the reply's next tokens (of %d slots looked at)\n", keep, all);
    }
    // ---- slots batched equal each alone; n_live
    {
        int same = 0;
        for (int j = 0; j < 4; ++j) {
            const RoundResult r1 = run_round(G, {real[j]});
            same += same_bits(r1, 0, R4, j);
        }
        std::vector<DraftSlot> rev = {real[3], real[1], real[2], real[0]};
        const RoundResult Rr = run_round(G, rev);
        const bool perm = same_bits(Rr, 0, R4, 3) && same_bits(Rr, 3, R4, 0) && same_bits(Rr, 1, R4, 1);
        const RoundResult Rl = run_round(G, real, 4, 2);
        const bool lv = same_bits(Rl, 0, R4, 0) && same_bits(Rl, 1, R4, 1);
        ck.check(same == 4 && perm && lv,
                 "bit identity: each slot alone equals its row in the 4-slot pass (%d/4), permuted slots %s, n_live 2 of 4 %s",
                 same, perm ? "equal" : "DIFFER", lv ? "equal" : "DIFFER");
    }
    // ---- long context: positions 0..2299 (taps cycled), ring 2 wraps; blocks at 2300 with lo 0 and lo 2200
    {
        const int TW = 2300;
        std::vector<float> tw(size_t(32) * kDraftTapWidth);
        for (int i0 = 0; i0 < TW; i0 += 32) {
            const int k = std::min(32, TW - i0);
            for (int i = 0; i < k; ++i)
                std::memcpy(tw.data() + size_t(i) * kDraftTapWidth, tp + size_t((i0 + i) % T) * kDraftTapWidth, kDraftTapWidth * 4);
            commit_rows(G, tw.data(), kDraftTapWidth, pos.data() + i0, 2, k, nullptr, 32);
        }
        const int* wp = fx.get("wrap_pos").as<int>();
        const int* wa = fx.get("wrap_anchor").as<int>();
        const int* wl = fx.get("wrap_lo").as<int>();
        std::vector<DraftSlot> ws = {{2, wa[0], wp[0], wl[0]}, {2, wa[1], wp[1], wl[1]}};
        const RoundResult RW = run_round(G, ws);
        compare_case(ck, fx, "wrap", 0, RW, 0, 2e-2);
        compare_case(ck, fx, "wrap", 1, RW, 1, 2e-2);
    }
    // ---- spec 08 4.11's made-up context, ring 3
    {
        const float* st = fx.get("s411_taps").as<float>();
        commit_rows(G, st, kDraftTapWidth, pos.data(), 3, 3, nullptr, 3);
        const RoundResult RS = run_round(G, {{3, 9419, 3, 0}});
        compare_case(ck, fx, "s411", 0, RS, 0, 1e-1);
    }
    // ---- a captured graph (commit of 8 rows + round of 4 slots) equals plain launches
    {
        std::vector<int> ends = {1 << 30, 1 << 30, 1 << 30, 1 << 30};
        CK(cudaMemcpyAsync(G.ring_end, ends.data(), 16, cudaMemcpyHostToDevice, G.st));
        std::vector<DraftCommitRow> rows(8);
        for (int i = 0; i < 8; ++i) rows[i] = {3, 100 + i};
        CK(cudaMemcpyAsync(G.crows, rows.data(), sizeof(DraftCommitRow) * 8, cudaMemcpyHostToDevice, G.st));
        CK(cudaMemcpyAsync(G.taps, tp + size_t(100) * kDraftTapWidth, size_t(8) * kDraftTapWidth * 4, cudaMemcpyHostToDevice,
                           G.st));
        std::vector<DraftSlot> gs = {real[0], real[1], {3, 77, 108, 100}, real[3]};
        CK(cudaMemcpyAsync(G.slots, gs.data(), sizeof(DraftSlot) * 4, cudaMemcpyHostToDevice, G.st));
        auto body = [&] {
            CK(draft_commit(G.m, G.rings, G.taps, kDraftTapWidth, G.crows, 8, nullptr, G.ring_end, G.scratch, G.st));
            CK(draft_round(G.m, G.rings, G.slots, 4, nullptr, G.out, G.scratch, G.st));
        };
        CK(draft_rings_clear(G.rings, 3, G.st));
        CK(cudaMemsetAsync(G.rings.kv + 3 * kDraftRingKvBytes / 2, 0, kDraftRingKvBytes, G.st));
        body();
        CK(cudaStreamSynchronize(G.st));
        const RoundResult plain = run_round(G, gs);
        auto kv_plain = fix::to_host(G.rings.kv + 3 * kDraftRingKvBytes / 2, kDraftRingKvBytes / 2);
        CK(draft_rings_clear(G.rings, 3, G.st));
        CK(cudaMemsetAsync(G.rings.kv + 3 * kDraftRingKvBytes / 2, 0, kDraftRingKvBytes, G.st));
        cudaGraph_t gr;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(G.st, cudaStreamCaptureModeGlobal));
        body();
        CK(cudaStreamEndCapture(G.st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        CK(cudaGraphLaunch(ge, G.st));
        CK(cudaStreamSynchronize(G.st));
        RoundResult viag;
        {
            const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
            viag.h = fix::to_host(d.h, size_t(4) * 8 * 2048);
            viag.cand = fix::to_host(d.cand, 4 * 112);
            viag.un = fix::to_host(d.un, 4 * 112);
            viag.g = fix::to_host(d.g, 4 * 7 * 256);
            viag.path = fix::to_host(d.path, 4 * 112);
            viag.drafts = fix::to_host(G.out.drafts, 28);
            viag.q = fix::to_host(G.out.q, 28);
        }
        auto kv_graph = fix::to_host(G.rings.kv + 3 * kDraftRingKvBytes / 2, kDraftRingKvBytes / 2);
        bool eq = kv_plain == kv_graph;
        for (int j = 0; j < 4; ++j) eq &= same_bits(viag, j, plain, j);
        ck.check(eq, "graph (commit 8 rows + round of 4 slots, PDL) equals plain launches: ring cells and every output");
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
    }
    return 0;
}

// The candidate screen (draft_screen_build): on the 4 real blocks (ring 0 from run_checks) the screened candidates
// against the full head's: the full head's best candidate kept in every row, its 16 found mostly, drafts equal; and
// bit identity of each slot alone against the 4-slot pass.
void run_screen_checks(Gpu& G, const fix::Fixture& fx, Checks& ck, const DraftModel& ms) {
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    std::vector<DraftSlot> real(4);
    for (int j = 0; j < 4; ++j) real[j] = {0, ranc[j], rpos[j], 0};
    const DraftModel full = G.m;
    const RoundResult F = run_round(G, real);
    G.m = ms;
    const RoundResult S = run_round(G, real);
    int found = 0, top1 = 0, same_list = 0, drafts = 0;
    double verr = 0;
    for (int r = 0; r < 28; ++r) {
        const int* a = F.cand.data() + r * 16;
        const int* b = S.cand.data() + r * 16;
        top1 += a[0] == b[0];
        same_list += std::memcmp(a, b, 64) == 0;
        for (int c = 0; c < 16; ++c) {
            const int* f = std::find(b, b + 16, a[c]);
            if (f == b + 16) continue;
            ++found;
            verr = std::max(verr, double(std::fabs(F.un[r * 16 + c] - S.un[r * 16 + (f - b)])));
        }
    }
    for (int i = 0; i < 28; ++i) drafts += F.drafts[i] == S.drafts[i];
    ck.check(top1 == 28 && found >= 28 * 15 && drafts == 28,
             "screen on 4 real blocks: best candidate equal %d/28 rows, the full head's 16 found %d/%d, same list %d/28, "
             "values of common ids max |diff| %.1e; drafts equal %d/28",
             top1, found, 28 * 16, same_list, verr, drafts);
    int same = 0;
    for (int j = 0; j < 4; ++j) same += same_bits(run_round(G, {real[j]}), 0, S, j);
    ck.check(same == 4, "screen: each slot alone equals its row in the 4-slot pass (%d/4)", same);
    G.m = full;
}

// The tensor-core attention (DraftModel::tc_attn) with the BF16 matrices: layer 0's attention output and h of the 4
// real blocks against the reference, the drafts against the f32 attention's; bit identity across slot groupings.
void run_tc_checks(Gpu& G, const fix::Fixture& fx, Checks& ck) {
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    std::vector<DraftSlot> real(4);
    for (int j = 0; j < 4; ++j) real[j] = {0, ranc[j], rpos[j], 0};
    const RoundResult F = run_round(G, real);
    const DraftModel keep = G.m;
    G.m.tc_attn = true;
    const RoundResult R = run_round(G, real);
    const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
    auto att = fix::to_host(d.l0_att, size_t(32) * 2048);
    const double ae = rel_rms(att.data(), fx.get("real_l0_att").as<float>(), att.size());
    double worst = 0;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 8; ++i)
            worst = std::max(worst, rel_rms(R.h.data() + (size_t(j) * 8 + i) * 2048,
                                            fx.get("real_h").as<float>() + (size_t(j) * 8 + i) * 2048, 2048));
    int drafts = 0;
    for (int i = 0; i < 28; ++i) drafts += R.drafts[i] == F.drafts[i];
    ck.check(ae < 5e-3 && worst < 5e-2 && drafts >= 26,
             "tensor-core attention, 4 real blocks: layer 0 att rel. RMS %.1e (bound 5e-3), h largest %.1e (bound 5e-2), "
             "drafts equal to the f32 attention's %d/28", ae, worst, drafts);
    int same = 0;
    for (int j = 0; j < 4; ++j) same += same_bits(run_round(G, {real[j]}), 0, R, j);
    ck.check(same == 4, "tensor-core attention: each slot alone equals its row in the 4-slot pass (%d/4)", same);
    G.m = keep;
}

// The drafter's matrices in NVFP4 (draft_compress, in place, after every BF16 check): on the 4 real blocks the h rows
// against the reference (rel. RMS), the drafts against the BF16 drafter's, and bit identity across slot groupings.
void run_fp4_checks(Gpu& G, const fix::Fixture& fx, Checks& ck, const RoundResult& bf) {
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    std::vector<DraftSlot> real(4);
    for (int j = 0; j < 4; ++j) real[j] = {0, ranc[j], rpos[j], 0};
    const RoundResult R = run_round(G, real);
    double worst = 0;
    std::printf("info: NVFP4 h rel. RMS per block row 0..7:");
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 8; ++i) {
            const double e = rel_rms(R.h.data() + (size_t(j) * 8 + i) * 2048,
                                     fx.get("real_h").as<float>() + (size_t(j) * 8 + i) * 2048, 2048);
            std::printf("%s%.3f", i ? " " : " | ", e);
            worst = std::max(worst, e);
        }
    std::printf("\n");
    int drafts = 0;
    for (int i = 0; i < 28; ++i) drafts += R.drafts[i] == bf.drafts[i];
    ck.check(worst < 0.35 && drafts >= 24,
             "NVFP4 drafter on 4 real blocks: h rel. RMS to the reference, largest %.2e (bound 0.35); drafts equal to the "
             "BF16 drafter's %d/28", worst, drafts);
    int same = 0;
    for (int j = 0; j < 4; ++j) same += same_bits(run_round(G, {real[j]}), 0, R, j);
    ck.check(same == 4, "NVFP4 drafter: each slot alone equals its row in the 4-slot pass (%d/4)", same);

    // The engine's f16 taps (each f32 tap rounded to nearest): the NVFP4 fc rounds its input to f16 at the mma, so
    // the commit writes the same cells as with f32 taps. Real taps, ring 1 with f32 in groups of 32, ring 2 with f16
    // in groups of 1..32 (the fc product through draft_prod_rows).
    const auto& taps = fx.get("taps");
    const int T = int(taps.dims[0]);
    const float* tp = taps.as<float>();
    std::vector<int> pos(T);
    for (int i = 0; i < T; ++i) pos[i] = i;
    CK(draft_rings_clear(G.rings, 1, G.st));
    CK(draft_rings_clear(G.rings, 2, G.st));
    commit_rows(G, tp, kDraftTapWidth, pos.data(), 1, T, nullptr, 32);
    uint16_t* t16 = reinterpret_cast<uint16_t*>(G.taps);   // 32 f16 rows fit in the f32 tap buffer
    for (int i0 = 0, g = 0; i0 < T; ++g) {
        static const int gs[] = {7, 8, 9, 16, 24, 1, 2, 4, 8, 32};   // NT 1..4 of draft_prod_rows
        const int k = std::min(gs[g % 10], T - i0);
        std::vector<DraftCommitRow> rows(k);
        std::vector<uint16_t> h(size_t(k) * kDraftTapWidth);
        for (int i = 0; i < k; ++i) {
            rows[i] = {2, pos[i0 + i]};
            for (int e = 0; e < kDraftTapWidth; ++e)
                h[size_t(i) * kDraftTapWidth + e] = __half_as_ushort(__float2half_rn(tp[size_t(i0 + i) * kDraftTapWidth + e]));
        }
        // on G.st: a cudaMemcpy from pageable memory may return before its DMA lands, unordered with G.st's kernels
        CK(cudaMemcpyAsync(G.crows, rows.data(), k * sizeof(DraftCommitRow), cudaMemcpyHostToDevice, G.st));
        CK(cudaMemcpyAsync(t16, h.data(), h.size() * 2, cudaMemcpyHostToDevice, G.st));
        CK(draft_commit(G.m, G.rings, t16, kDraftTapWidth, G.crows, k, nullptr, nullptr, G.scratch, G.st));
        CK(cudaStreamSynchronize(G.st));
        i0 += k;
    }
    const std::vector<uint16_t> kv = fix::to_host(G.rings.kv, 3 * kDraftRingKvBytes / 2);
    const std::vector<int> tag = fix::to_host(G.rings.tag, 3 * kDraftRingCells);
    size_t diff = 0;
    for (int l = 0; l < 5; ++l)
        diff += std::memcmp(kv.data() + kDraftRingKvBytes / 2 + size_t(l) * kDraftRingCells * 512,
                            kv.data() + kDraftRingKvBytes + size_t(l) * kDraftRingCells * 512, size_t(T) * 1024) != 0;
    const bool tags = std::memcmp(tag.data() + kDraftRingCells, tag.data() + 2 * kDraftRingCells, T * 4) == 0;
    ck.check(diff == 0 && tags, "NVFP4 commit of %d real positions with f16 taps (groups of 1..32) = f32 taps: %zu "
             "layers differ, tags %s", T, diff, tags ? "equal" : "differ");
}

// Lever 68b (README "Many-row commit"): draft_commit_rows against the engine's ring commit before it (32-row f16
// commits, each with its live count from the device) on the NVFP4 drafter. Taps: the fixture's real rows, each copy
// scaled by its own factor (distinct rows), as f16. Cases of ncap / live rows / first position (the last two wrap the
// ring's cells) with the fc product as tiles and, up to 128 rows, as draft_prod_rows; ring 1 by the 32-row commits,
// ring 2 by one pass, both cleared first; every kv byte and tag of the two rings compared. speed 1: both forms as graphs
// (the engine's ring graphs), median of 7 launches; at 2,048 rows also the tile shapes of fc and k|v, alone and in the
// pass; then (and with speed 2 alone) the many-row windows' commit of lever 68d.
void run_commit_rows(Gpu& G, const fix::Fixture& fx, Checks& ck, int speed) {
    constexpr int kMax = 2080;   // the engine's kRingTapRows
    const auto& taps = fx.get("taps");
    const int T0 = int(taps.dims[0]);
    const float* tp = taps.as<float>();
    std::vector<uint16_t> h(size_t(kMax) * kDraftTapWidth);
    for (int i = 0; i < kMax; ++i) {
        const float f = 0.75f + 0.5f * float((i * 37) % 101) / 101.f;
        for (int e = 0; e < kDraftTapWidth; ++e)
            h[size_t(i) * kDraftTapWidth + e] = __half_as_ushort(__float2half_rn(f * tp[size_t(i % T0) * kDraftTapWidth + e]));
    }
    uint16_t* t16 = nullptr;
    DraftCommitRow* rows = nullptr;
    int* cnt = nullptr;   // [0..64] the 32-row calls' live counts, [65] the pass's
    void* work = nullptr;
    CK(cudaMalloc(&t16, h.size() * 2));
    CK(cudaMalloc(&rows, sizeof(DraftCommitRow) * kMax));
    CK(cudaMalloc(&cnt, 4 * 66));
    CK(cudaMalloc(&work, draft_commit_rows_bytes(kMax)));
    CK(cudaMemcpyAsync(t16, h.data(), h.size() * 2, cudaMemcpyHostToDevice, G.st));
    CK(cudaStreamSynchronize(G.st));
    // the commit of `ncap` rows (live of them) for ring `ring` from position p0: 32-row calls (old) or one pass
    auto setup = [&](int ring, int ncap, int live, int p0) {
        std::vector<DraftCommitRow> r(kMax);
        std::vector<int> c(66);
        for (int i = 0; i < kMax; ++i) r[i] = {ring, p0 + i};
        for (int k = 0; k < 65; ++k) c[k] = std::clamp(live - 32 * k, 0, 32);
        c[65] = live;
        (void)ncap;
        CK(cudaMemcpyAsync(rows, r.data(), sizeof(DraftCommitRow) * kMax, cudaMemcpyHostToDevice, G.st));
        CK(cudaMemcpyAsync(cnt, c.data(), 4 * 66, cudaMemcpyHostToDevice, G.st));
        CK(cudaStreamSynchronize(G.st));
    };
    auto old_form = [&](int ncap) {
        for (int k = 0; 32 * k < ncap; ++k)
            CK(draft_commit(G.m, G.rings, t16 + size_t(32) * k * kDraftTapWidth, kDraftTapWidth, rows + 32 * k, 32, cnt + k,
                            nullptr, G.scratch, G.st));
    };
    auto new_form = [&](int ncap) {
        CK(draft_commit_rows(G.m, G.rings, t16, kDraftTapWidth, rows, ncap, cnt + 65, nullptr, work, G.scratch, G.st));
    };
    struct Case {
        int ncap, live, p0, fc;
    } cases[] = {{2080, 2063, 5000, -1}, {2048, 2047, 0, -1}, {1024, 1000, 2050, -1}, {256, 200, 7, -1},
                 {128, 100, 2000, -1},   {128, 128, 70, 0},   {64, 33, 2040, 0},      {64, 64, 0, 1},
                 {2048, 2047, 100, 2},   {2048, 2000, 9, 3},  {32, 17, 900, -1}};
    for (const Case& c : cases) {
        CK(draft_rings_clear(G.rings, 1, G.st));
        CK(draft_rings_clear(G.rings, 2, G.st));
        CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(G.rings.kv) + kDraftRingKvBytes, 0, 2 * kDraftRingKvBytes, G.st));
        setup(1, c.ncap, c.live, c.p0);
        old_form(c.ncap);
        CK(cudaStreamSynchronize(G.st));
        setup(2, c.ncap, c.live, c.p0);
        g_draft_commit_fc = c.fc, g_draft_commit_kv = c.fc > 0 ? c.fc : -1;
        new_form(c.ncap);
        CK(cudaStreamSynchronize(G.st));
        g_draft_commit_fc = g_draft_commit_kv = -1;
        const std::vector<uint16_t> kv = fix::to_host(G.rings.kv, 3 * kDraftRingKvBytes / 2);
        const std::vector<int> tag = fix::to_host(G.rings.tag, 3 * kDraftRingCells);
        const bool kv_eq = std::memcmp(kv.data() + kDraftRingKvBytes / 2, kv.data() + kDraftRingKvBytes, kDraftRingKvBytes) == 0;
        int set = 0, tag_eq = 1;
        for (int i = 0; i < kDraftRingCells; ++i) {
            tag_eq &= tag[kDraftRingCells + i] == tag[2 * kDraftRingCells + i];
            set += tag[2 * kDraftRingCells + i] >= 0;
        }
        ck.check(kv_eq && tag_eq && set == c.live,
                 "many-row commit (lever 68b), %d rows (%d live) from position %d, products %s: ring = 32-row commits' "
                 "(kv %s, tags %s, %d cells set)", c.ncap, c.live, c.p0,
                 c.fc == 0 ? "fc draft_prod_rows" : c.fc > 0 ? (c.fc == 1 ? "tiles 64x128" : c.fc == 2 ? "tiles 128x64" : "tiles 128x128")
                           : "default",
                 kv_eq ? "equal" : "DIFFER", tag_eq ? "equal" : "DIFFER", set);
    }
    // Lever 68d: a many-row window's commit (the engine's record(): 32-row slices, each with its live count, gated by
    // ring_end, against one pass with all live rows and the same ring_end). Rows of one or two slots (a joint window),
    // consecutive positions per slot from p0 (2,000 wraps the ring's cells); the old form writes rings 0 / 1 of a ring
    // set of its own, the pass rings 2 / 3, every kv byte and tag compared per slot.
    DraftRings wr{nullptr, nullptr, 4};
    int* wend = nullptr;
    CK(cudaMalloc(&wr.kv, kDraftRingKvBytes * 4));
    CK(cudaMalloc(&wr.tag, kDraftRingTagBytes * 4));
    CK(cudaMalloc(&wend, 16));
    struct WideCase {
        int ncap, live, split;   // rows [0, split) slot 0, [split, ncap) slot 1
        int p0[2], keep[2];      // per slot: first position, rows kept (ring_end = p0 + keep)
    };
    // rows, live counts and ring ends of a case; a slot's rows go to ring slot + ring_add (slices 0, the pass 2)
    auto wide_setup = [&](const WideCase& c, int ring_add) {
        std::vector<DraftCommitRow> r(kMax);
        std::vector<int> cn(66), e(4);
        for (int i = 0; i < c.ncap; ++i) {
            const int sl = i < c.split ? 0 : 1;
            r[i] = {sl + ring_add, c.p0[sl] + (sl ? i - c.split : i)};
        }
        for (int k = 0; k < 65; ++k) cn[k] = std::clamp(c.live - 32 * k, 0, 32);
        cn[65] = c.live;
        for (int sl = 0; sl < 2; ++sl) e[sl] = e[sl + 2] = c.p0[sl] + c.keep[sl];
        CK(cudaMemcpyAsync(rows, r.data(), sizeof(DraftCommitRow) * kMax, cudaMemcpyHostToDevice, G.st));
        CK(cudaMemcpyAsync(cnt, cn.data(), 4 * 66, cudaMemcpyHostToDevice, G.st));
        CK(cudaMemcpyAsync(wend, e.data(), 16, cudaMemcpyHostToDevice, G.st));
        CK(cudaStreamSynchronize(G.st));
    };
    auto wide_old = [&](int ncap, const int* end) {
        for (int k = 0; 32 * k < ncap; ++k)
            CK(draft_commit(G.m, wr, t16 + size_t(32) * k * kDraftTapWidth, kDraftTapWidth, rows + 32 * k, 32, cnt + k, end,
                            G.scratch, G.st));
    };
    auto wide_new = [&](int ncap) {
        CK(draft_commit_rows(G.m, wr, t16, kDraftTapWidth, rows, ncap, cnt + 65, wend, work, G.scratch, G.st));
    };
    const WideCase wcases[] = {{128, 128, 128, {1990, 0}, {77, 0}},  {128, 65, 128, {300, 0}, {65, 0}},
                               {128, 100, 128, {2040, 0}, {1, 0}},   {128, 113, 60, {500, 2030}, {31, 50}},
                               {128, 128, 64, {7, 1200}, {64, 64}},  {64, 64, 64, {2050, 0}, {40, 0}},
                               {64, 47, 20, {10, 2000}, {20, 0}}};
    for (const WideCase& c : wcases) {
        CK(draft_rings_clear(wr, -1, G.st));
        CK(cudaMemsetAsync(wr.kv, 0, kDraftRingKvBytes * 4, G.st));
        wide_setup(c, 0);
        wide_old(c.ncap, wend);
        CK(cudaStreamSynchronize(G.st));
        wide_setup(c, 2);
        wide_new(c.ncap);
        CK(cudaStreamSynchronize(G.st));
        const std::vector<uint16_t> kv = fix::to_host(wr.kv, 4 * kDraftRingKvBytes / 2);
        const std::vector<int> tag = fix::to_host(wr.tag, 4 * kDraftRingCells);
        bool kv_eq = true, tag_eq = true;
        int set = 0, want = 0;
        for (int sl = 0; sl < 2; ++sl) {
            kv_eq &= std::memcmp(kv.data() + size_t(sl) * kDraftRingKvBytes / 2, kv.data() + size_t(sl + 2) * kDraftRingKvBytes / 2,
                                 kDraftRingKvBytes) == 0;
            for (int i = 0; i < kDraftRingCells; ++i) {
                tag_eq &= tag[size_t(sl) * kDraftRingCells + i] == tag[size_t(sl + 2) * kDraftRingCells + i];
                set += tag[size_t(sl + 2) * kDraftRingCells + i] >= 0;
            }
            const int lo = sl ? c.split : 0, hi = std::min(c.live, sl ? c.ncap : c.split);
            want += std::clamp(std::min(hi - lo, c.keep[sl]), 0, c.ncap);
        }
        ck.check(kv_eq && tag_eq && set == want,
                 "many-row window commit (lever 68d), %d rows (%d live; slot 0 rows 0..%d from %d keeps %d, slot 1 from %d "
                 "keeps %d): one pass with ring_end = 32-row slices' (kv %s, tags %s, %d cells set of %d)",
                 c.ncap, c.live, c.split - 1, c.p0[0], c.keep[0], c.p0[1], c.keep[1], kv_eq ? "equal" : "DIFFER",
                 tag_eq ? "equal" : "DIFFER", set, want);
    }
    if (speed == 1) {
        // a graph of `body`, median of 7 launches (us)
        auto timed = [&](const std::function<void()>& body) {
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(G.st, cudaStreamCaptureModeGlobal));
            body();
            CK(cudaStreamEndCapture(G.st, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            auto [best, med] = fix::time_ms([&] { CK(cudaGraphLaunch(ge, G.st)); }, 7, G.st);
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(gr));
            return std::pair<double, double>{med * 1000, best * 1000};
        };
        std::printf("ring commit (graph; median of 7): 32-row calls against one pass; fc %d chains, k|v %d chains\n",
                    G.m.fc.chains, G.m.layer[0].kv.chains);
        for (const int n : {64, 128, 256, 512, 1024, 2048, 2080}) {
            setup(1, n, n == 2048 ? 2047 : n, 3000);
            for (int form = 0; form < (n <= kDraftRowsMax ? 4 : 3); ++form) {
                g_draft_commit_fc = form == 2 ? 1 : form == 3 ? 0 : -1;
                const auto [med, best] = timed([&] {
                    if (form == 0) old_form(n);
                    else new_form(n);
                });
                g_draft_commit_fc = -1;
                static const char* const what[] = {"32-row calls", "one pass (default)", "one pass (fc tiles 64x128)",
                                                   "one pass (fc draft_prod_rows)"};
                std::printf("  %4d rows, %-30s %8.1f us (best %8.1f)\n", n, what[form], med, best);
            }
        }
        // 2,048 rows: tile shapes (1 64x128, 2 128x64, 3 128x128) of fc and of the 5 k|v products, alone and in the pass
        setup(1, 2048, 2047, 3000);
        float* e = static_cast<float*>(work);
        uint16_t* c16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(work) + ((size_t(2048) * 2560 * 4 + 255) & ~size_t(255)));
        CK(cudaMemsetAsync(c16, 0, size_t(2048) * kDraftHidden * 2, G.st));
        for (int sh = 1; sh <= 3; ++sh) {
            const auto [fm, fb] = timed([&] {
                CK(prod_rows_tiles(G.m.fc, t16, kDraftTapWidth, e, kDraftHidden, 2048, cnt + 65, G.st, true, ProdTileLaunch{sh}));
            });
            const auto [km, kb] = timed([&] {
                for (int l = 0; l < kDraftLayers; ++l)
                    CK(prod_rows_tiles(G.m.layer[l].kv, c16, kDraftHidden, e + 2 * l * 256, 2560, 2048, cnt + 65, G.st, true,
                                       ProdTileLaunch{sh}));
            });
            g_draft_commit_fc = sh;
            const auto [pf, pfb] = timed([&] { new_form(2048); });
            g_draft_commit_fc = -1, g_draft_commit_kv = sh;
            const auto [pk, pkb] = timed([&] { new_form(2048); });
            g_draft_commit_kv = -1;
            std::printf("  2048 rows, tile shape %d: fc alone %7.1f us, 5 k|v alone %7.1f us; the pass with fc in it %7.1f, "
                        "with k|v in it %7.1f\n", sh, fm, km, pf, pk);
        }
    }
    if (speed) {
        // Lever 68d: the many-row windows' commit (one slot, ring_end - p0 = live - 9 rows kept) at the live counts a 64-
        // and a 128-row graph runs with: the slices as the round runs them (ring_end), the pass, and the slices without
        // ring_end (the read's ring commit above). Graphs; 21 rounds of one launch each, interleaved, after a sync;
        // cold: each launch after a 96 MB memset that leaves none of the commit's 26 MB of weights in the 24 MiB L2, as
        // in a round, where the head and the accept run before the commit. Median (best) in us.
        void* evict = nullptr;
        CK(cudaMalloc(&evict, size_t(96) << 20));
        cudaEvent_t ea, eb;
        CK(cudaEventCreate(&ea));
        CK(cudaEventCreate(&eb));
        std::printf("window commit (graphs, 21 interleaved rounds): 32-row slices (ring_end) / one pass (ring_end) / "
                    "32-row slices without ring_end, median (best) us\n");
        for (const int n : {64, 128})
            for (const int live : {33, 48, 64, 65, 80, 96, 112, 128}) {
                if (live > n || (n == 128 && live <= 64)) continue;
                wide_setup(WideCase{n, live, n, {3000, 0}, {live - 9, 0}}, 0);
                const std::function<void()> body[3] = {[&] { wide_old(n, wend); }, [&] { wide_new(n); },
                                                       [&] { wide_old(n, nullptr); }};
                cudaGraph_t gr[3];
                cudaGraphExec_t ge[3];
                for (int f = 0; f < 3; ++f) {
                    CK(cudaStreamBeginCapture(G.st, cudaStreamCaptureModeGlobal));
                    body[f]();
                    CK(cudaStreamEndCapture(G.st, &gr[f]));
                    CK(cudaGraphInstantiate(&ge[f], gr[f], 0));
                }
                for (int cold = 0; cold < 2; ++cold) {
                    std::vector<float> t[3];
                    for (int r = -2; r < 21; ++r)
                        for (int f = 0; f < 3; ++f) {
                            if (cold) CK(cudaMemsetAsync(evict, r & 0xff, size_t(96) << 20, G.st));
                            CK(cudaEventRecord(ea, G.st));
                            CK(cudaGraphLaunch(ge[f], G.st));
                            CK(cudaEventRecord(eb, G.st));
                            CK(cudaEventSynchronize(eb));
                            float ms = 0;
                            CK(cudaEventElapsedTime(&ms, ea, eb));
                            if (r >= 0) t[f].push_back(ms * 1000.f);
                        }
                    for (auto& v : t) std::sort(v.begin(), v.end());
                    std::printf("  %3d-row graph, %3d live, %s L2: %7.1f (%7.1f) / %7.1f (%7.1f) / %7.1f (%7.1f)\n", n, live,
                                cold ? "cold" : "warm", t[0][10], t[0][0], t[1][10], t[1][0], t[2][10], t[2][0]);
                }
                for (int f = 0; f < 3; ++f) {
                    CK(cudaGraphExecDestroy(ge[f]));
                    CK(cudaGraphDestroy(gr[f]));
                }
            }
        CK(cudaEventDestroy(ea));
        CK(cudaEventDestroy(eb));
        CK(cudaFree(evict));
    }
    CK(cudaFree(wr.kv));
    CK(cudaFree(wr.tag));
    CK(cudaFree(wend));
    CK(cudaFree(t16));
    CK(cudaFree(rows));
    CK(cudaFree(cnt));
    CK(cudaFree(work));
}

// Passes of 8 and 16 slots (above 4 the products run as prod_rows tiles and the head selection in groups of 32 rows):
// every slot alone equals its row in the wide pass, an 8-slot pass equals the first 8 rows of the 16-slot one, a
// 5-slot pass (slots 3..7) its rows, and a 16-slot pass with n_live 11 the first 11. Slots on ring 0 (the real taps
// of run_checks): the 4 real positions, then other anchors 3, 6 and 9 positions earlier.
void run_wide_checks(Gpu& G, const fix::Fixture& fx, Checks& ck, const char* what) {
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    std::vector<DraftSlot> sl(kDraftMaxSlots);
    for (int j = 0; j < kDraftMaxSlots; ++j) sl[j] = {0, ranc[j % 4] + j / 4, rpos[j % 4] - 3 * (j / 4), 0};
    const RoundResult W16 = run_round(G, sl);
    int alone = 0;
    for (int j = 0; j < kDraftMaxSlots; ++j) alone += same_bits(run_round(G, {sl[j]}), 0, W16, j);
    const RoundResult W8 = run_round(G, std::vector<DraftSlot>(sl.begin(), sl.begin() + 8));
    int eight = 0;
    for (int j = 0; j < 8; ++j) eight += same_bits(W8, j, W16, j);
    const RoundResult L11 = run_round(G, sl, kDraftMaxSlots, 11);
    int live = 0;
    for (int j = 0; j < 11; ++j) live += same_bits(L11, j, W16, j);
    const RoundResult W5 = run_round(G, std::vector<DraftSlot>(sl.begin() + 3, sl.begin() + 8));
    int five = 0;
    for (int j = 0; j < 5; ++j) five += same_bits(W5, j, W16, j + 3);
    ck.check(alone == kDraftMaxSlots && eight == 8 && live == 11 && five == 5,
             "%s: bit identity of wide passes: each slot alone = its row in the 16-slot pass %d/16, 8-slot pass %d/8, "
             "5 slots (3..7) %d/5, n_live 11 of 16 %d/11", what, alone, eight, five, live);
}

// A ring full of context (2,132 positions committed: every block row reads 2,047), for the speed runs.
void fill_ring(Gpu& G, const DraftRings& rings, int ring) {
    std::vector<DraftCommitRow> rows(32);
    std::vector<float> taps(size_t(32) * kDraftTapWidth, 0.01f + 0.001f * ring);
    CK(cudaMemcpyAsync(G.taps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice, G.st));
    for (int i0 = 0; i0 < 2132; i0 += 32) {
        for (int i = 0; i < 32; ++i) rows[i] = {ring, i0 + i};
        CK(cudaMemcpyAsync(G.crows, rows.data(), sizeof(DraftCommitRow) * 32, cudaMemcpyHostToDevice, G.st));
        CK(draft_commit(G.m, rings, G.taps, kDraftTapWidth, G.crows, 32, nullptr, nullptr, G.scratch, G.st));
        CK(cudaStreamSynchronize(G.st));   // rows and taps are filled again for the next commit
    }
}

// Lever 20f (README "9..16 slots"): the drafter at 9..16 slots with the hot screen, the forms before (g_draft_many and
// g_draft_hot_pick 0: prod_rows' default tiles, hot_select) and after (-1). Bits: whole rounds at 9, 10, 12, 16 slots
// (n_live too), on every script group, on group 0 alone, and there with extras that win places (ring 0: 300 ids outside
// it), the screen's values poisoned before
// the new form runs (a chunk it skipped and the pick read anyway would show), every output bit for bit. Speed: block,
// candidates + walk and the round at 16 slots on full rings (one shared, or one per slot), graphs of 5 calls captured
// in both forms and launched A B B A three times in this one process (median of 7 launches each, then of the legs).
void run_many(Gpu& G, const fix::Fixture& fx, Checks& ck, const std::vector<int>& extras, bool speed) {
    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    const std::vector<int> ids = core_ids(G.m);
    std::vector<DraftSlot> sl(kDraftMaxSlots);
    for (int j = 0; j < kDraftMaxSlots; ++j) sl[j] = {0, ranc[j % 4] + j / 4, rpos[j % 4] - 3 * (j / 4), 0};
    int* dex = nullptr;
    int* dexn = nullptr;
    CK(cudaMalloc(&dex, size_t(G.rings.count) * kDraftExtra * 4));
    CK(cudaMalloc(&dexn, size_t(G.rings.count) * 4));
    std::vector<int> hx(size_t(G.rings.count) * kDraftExtra, 0), hxn(G.rings.count, 0);
    std::copy(extras.begin(), extras.end(), hx.begin());
    hxn[0] = static_cast<int>(extras.size());
    CK(cudaMemcpyAsync(dex, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice, G.st));
    CK(cudaMemcpyAsync(dexn, hxn.data(), hxn.size() * 4, cudaMemcpyHostToDevice, G.st));
    int same = 0, total = 0, xcand = 0;
    for (int v = 0; v < 3; ++v) {
        const bool ex = v == 2;
        set_groups(G, {v ? 1 : kAllGroups, 1, 1, 1});
        G.m.extra = ex ? dex : nullptr, G.m.extra_n = ex ? dexn : nullptr;
        for (int n : {9, 10, 12, 16})
            for (int live : {-1, n - 3}) {
                const std::vector<DraftSlot> s(sl.begin(), sl.begin() + n);
                g_draft_many = 0, g_draft_hot_pick = 0;
                const RoundResult a = run_round(G, s, n, live);
                g_draft_many = -1, g_draft_hot_pick = -1;
                CK(cudaMemsetAsync(draft_debug(G.scratch, G.m.scratch_slots).z, 0x7F,
                                   size_t(n) * kDraftDrafts * G.m.screen.M * 4, G.st));
                const RoundResult b = run_round(G, s, n, live);
                const int m = live >= 0 ? live : n;
                for (int j = 0; j < m; ++j) same += same_bits(a, j, b, j);
                total += m;
                if (ex)
                    for (int c : b.cand) xcand += !std::binary_search(ids.begin(), ids.end(), c);
            }
    }
    G.m.extra = nullptr, G.m.extra_n = nullptr;
    ck.check(same == total, "9..16 slots (lever 20f), hot screen %d ids: new forms vs before: %d of %d slots bit for bit "
             "(9, 10, 12, 16 slots, n_live, all script groups, group 0, group 0 and 300 extras; %d candidates from the extras)",
             int(ids.size()), same, total, xcand);
    CK(cudaFree(dex));
    CK(cudaFree(dexn));
    if (!speed) return;

    // one shared full ring (ring 3; its cells stay in L2 across the slots) and 16 rings of their own (the engine's
    // case: every slot reads its own 10.5 MB of cells per call)
    fill_ring(G, G.rings, 3);
    DraftRings own{};
    own.count = kDraftMaxSlots;
    CK(cudaMalloc(&own.kv, kDraftRingKvBytes * own.count));
    CK(cudaMalloc(&own.tag, kDraftRingTagBytes * own.count));
    CK(draft_rings_clear(own, -1, G.st));
    for (int r = 0; r < own.count; ++r) fill_ring(G, own, r);
    DraftSlot* sown = nullptr;   // [0, 16): full own rings; [16, 32): own rings, 300 positions each
    CK(cudaMalloc(&sown, sizeof(DraftSlot) * kDraftMaxSlots * 2));
    {
        std::vector<DraftSlot> sp(kDraftMaxSlots), so(kDraftMaxSlots * 2);
        for (int j = 0; j < kDraftMaxSlots; ++j)
            sp[j] = {3, 1000 + j, 2132, 0}, so[j] = {j, 1000 + j, 2132, 0}, so[kDraftMaxSlots + j] = {j, 1000 + j, 300, 0};
        CK(cudaMemcpyAsync(G.slots, sp.data(), sizeof(DraftSlot) * kDraftMaxSlots, cudaMemcpyHostToDevice, G.st));
        CK(cudaMemcpyAsync(sown, so.data(), sizeof(DraftSlot) * so.size(), cudaMemcpyHostToDevice, G.st));
        CK(cudaStreamSynchronize(G.st));
    }
    // live counts for the 16-slot form with fewer slots (the engine's second call at 17..31 slots, or 9..15 slots)
    int* dlive = nullptr;
    const int hlive[2] = {4, 8};
    CK(cudaMalloc(&dlive, sizeof(hlive)));
    CK(cudaMemcpy(dlive, hlive, sizeof(hlive), cudaMemcpyHostToDevice));
    struct Case {
        const char* name;
        int slots, what;   // 0 block, 1 candidates + walk, 2 round
        int own;           // 0 the shared ring, 1 16 full rings of their own, 2 own rings at 300 positions
        int live;          // 0 all slots, 1 / 2: 4 / 8 of them (n_live)
    } cases[] = {{"block, 16 slots", 16, 0, 0, 0},
                 {"candidates + walk, 16 slots", 16, 1, 0, 0},
                 {"round, 16 slots", 16, 2, 0, 0},
                 {"round, 12 slots", 12, 2, 0, 0},
                 {"block, 16 slots, own rings", 16, 0, 1, 0},
                 {"round, 16 slots, own rings", 16, 2, 1, 0},
                 {"block, 16 slots, own, 300 pos.", 16, 0, 2, 0},
                 {"round, 16 slots, own, 4 live", 16, 2, 1, 1},
                 {"round, 16 slots, own, 8 live", 16, 2, 1, 2}};
    constexpr int reps = 5;
    std::printf("9..16 slots, the block before / after lever 20f (graphs of %d calls, full ring, hot screen %d ids; us per call, "
                "A B B A x 3 in one process):\n", reps, int(ids.size()));
    for (const Case& c : cases) {
        cudaGraphExec_t ge[2];
        for (int f = 0; f < 2; ++f) {
            g_draft_many = f ? -1 : 0;
            const DraftRings& rg = c.own ? own : G.rings;
            const DraftSlot* sv = c.own == 2 ? sown + kDraftMaxSlots : c.own ? sown : G.slots;
            const int* nl = c.live ? dlive + c.live - 1 : nullptr;
            if (c.what == 1) {   // the walk reads h and counts made by a block
                CK(draft_block(G.m, rg, sv, c.slots, nl, G.scratch, G.st));
                CK(cudaStreamSynchronize(G.st));
            }
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(G.st, cudaStreamCaptureModeGlobal));
            for (int r = 0; r < reps; ++r) {
                if (c.what != 1) CK(draft_block(G.m, rg, sv, c.slots, nl, G.scratch, G.st));
                if (c.what != 0) CK(draft_walk(G.m, sv, c.slots, G.out, G.scratch, G.st));
            }
            CK(cudaStreamEndCapture(G.st, &gr));
            CK(cudaGraphInstantiate(&ge[f], gr, 0));
            CK(cudaGraphDestroy(gr));
        }
        g_draft_many = -1;
        std::vector<double> leg[2];
        for (int i = 0; i < 12; ++i) {
            const int f = (i & 3) == 1 || (i & 3) == 2;   // A B B A
            const auto [best, med] = fix::time_ms([&] { CK(cudaGraphLaunch(ge[f], G.st)); }, 7, G.st);
            (void)best;
            leg[f].push_back(med * 1000 / reps);
        }
        std::printf("  %-30s", c.name);
        double m2[2];
        for (int f = 0; f < 2; ++f) {
            std::printf(" %s", f ? " after" : "before");
            for (double v : leg[f]) std::printf(" %7.1f", v);
            std::sort(leg[f].begin(), leg[f].end());
            m2[f] = leg[f][leg[f].size() / 2];
        }
        std::printf("  -> %.1f / %.1f us (%+.1f %%)\n", m2[0], m2[1], 100.0 * (m2[1] / m2[0] - 1));
        for (auto& g : ge) CK(cudaGraphExecDestroy(g));
    }
    CK(cudaFree(dlive));
    CK(cudaFree(sown));
    CK(cudaFree(own.kv));
    CK(cudaFree(own.tag));
}

// The script groups (README "Script groups"). The table: every id in one group at most, the groups' ids of their own
// script, the added tokens in group 0. The rule: which last tokens turn a group on. The pass: rings with other groups
// each, at 1..16 slots, n_live: the pick after the gated screen == hot_select after the whole one (the screen's values and
// chunk keys poisoned before the pick), each slot the same in a pass of its own, its candidates from its groups.
void run_groups(Gpu& G, const fix::Fixture& fx, Checks& ck) {
    std::vector<int> ids(size_t(G.m.screen.M));
    CK(cudaMemcpy(ids.data(), G.m.hot, ids.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<int8_t> group(kHeadVocab), speaks(kHeadVocab);
    draft_vocab_groups(G.m, ids.data(), group.data(), speaks.data());
    int n[kDraftGroups + 1]{}, pads = 0, first[kDraftGroups];
    bool added = true;
    std::fill_n(first, kDraftGroups, -1);
    for (int id = 0; id < kDraftAdded0 + kDraftAdded; ++id) {
        ++n[group[size_t(id)]];
        const int sp = speaks[size_t(id)], g = group[size_t(id)];
        if (first[sp] < 0) first[sp] = id;
        if (id >= kDraftAdded0) added = added && g == 0 && sp == 0;
        else if (g >= 2 && g < kDraftGroups) pads += sp != g && !(g == 4 && sp == 3);   // chunks filled up with Latin ids
    }
    int total = 0;
    bool whole = added && group.back() == kDraftGroups;
    for (int g = 0; g < kDraftGroups; ++g) total += n[g], whole = whole && n[g] == (G.m.group_end[g] - (g ? G.m.group_end[g - 1] : 0)) * 128;
    ck.check(whole && total == G.m.screen.M && n[kDraftGroups] < 128 && pads < (kDraftGroups - 2) * 128,
             "script groups: %d / %d / %d / %d / %d / %d / %d ids, %d in none, %d Latin ids fill up the chunks of groups 2..6",
             n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[kDraftGroups], pads);
    std::vector<int> text(kDraftTextWindow, first[0]);
    auto on = [&](std::initializer_list<int> signs) {   // a text with these signs in it
        std::fill(text.begin(), text.end(), first[0]);
        int i = 3;
        for (int g : signs) text[size_t(i)] = first[g], i += 7;
        return draft_text_groups(speaks.data(), text.data(), int(text.size()));
    };
    const int want[] = {1, 1, 3, 5, 9, 1 | 8 | 16, 33, 65, 1 | 2 | 4};
    const int got[] = {on({}), on({1}), on({1, 1}), on({2}), on({3}), on({4}), on({5}), on({6}), on({1, 2, 1})};
    ck.check(std::equal(std::begin(want), std::end(want), got) && draft_text_groups(speaks.data(), text.data(), 0) == 1,
             "script groups: the rule on 9 texts (none, one and two Latin signs, Cyrillic, CJK, kana, Hangul, other, mixed)");

    const int* rpos = fx.get("real_pos").as<int>();
    const int* ranc = fx.get("real_anchor").as<int>();
    const int masks[4] = {1, 1 | 2, 1 | 8 | 16, kAllGroups};
    set_groups(G, {masks[0], masks[1], masks[2], masks[3]});
    std::vector<DraftSlot> sl(kDraftMaxSlots);
    for (int j = 0; j < kDraftMaxSlots; ++j) sl[j] = {j % 4, ranc[j % 3] + j / 4, rpos[j % 3] - 3 * (j / 4), 0};
    int same = 0, alone = 0, slots = 0, out = 0, late = 0;
    for (int k : {1, 2, 3, 4, 7, 8, 12, 16})
        for (int live : {-1, k - 1}) {
            if (!live) continue;
            const int m = live >= 0 ? live : k;
            const std::vector<DraftSlot> v(sl.begin() + (k < 16 ? k % 4 : 0), sl.begin() + (k < 16 ? k % 4 : 0) + k);
            g_draft_hot_pick = 0;
            const RoundResult a = run_round(G, v, k, live);
            g_draft_hot_pick = -1;
            const DraftDebug d = draft_debug(G.scratch, G.m.scratch_slots);
            CK(cudaMemsetAsync(d.z, 0x7F, size_t(k) * kDraftDrafts * G.m.screen.M * 4, G.st));
            CK(cudaMemsetAsync(d.ck, 0xFF, size_t(k) * kDraftDrafts * 2048 * 4, G.st));
            const RoundResult b = run_round(G, v, k, live);
            for (int j = 0; j < m; ++j, ++slots) {
                same += same_bits(a, j, b, j);
                for (int c = 0; c < 112; ++c) {
                    const int g = group[size_t(b.cand[size_t(j) * 112 + c])];
                    out += !(masks[v[size_t(j)].ring] >> g & 1), late += g > 0;
                }
                if (live < 0) alone += same_bits(run_round(G, {v[size_t(j)]}), 0, b, j);
                else ++alone;
            }
        }
    ck.check(same == slots && alone == slots && out == 0 && late > 0,
             "script groups, rings with other groups each: gated screen and pick == hot_select on the whole screen in %d, a "
             "slot alone the same in %d of %d slots (1..16 slots, n_live); %d candidates outside a slot's groups, %d in groups 1..6",
             same, alone, slots, out, late);
}

// What the script groups cost and save: the walk and the whole round on ring 3 (run_speed filled it) with the screen
// before them (one group of 131,072 rows: the first ones, whichever ids they hold), with group 0 alone, with one more
// group and with all; graphs of 5 calls, the forms in turn forth and back, three times (medians).
void run_groups_speed(Gpu& G) {
    constexpr int reps = 5, forms = 6;
    const int mask[forms] = {-1, 1, 1 | 2, 1 | 4, 1 | 8, kAllGroups};
    const DraftModel gm = G.m;
    std::printf("script groups (graphs of %d calls, us per call, medians of 6 legs): 131,072 rows | group 0 (%d) | 0 + 1 (Latin, "
                "%d) | 0 + 2 (Cyrillic) | 0 + 3 (CJK) | all (%d)\n", reps, gm.group_end[0] * 128, gm.group_end[1] * 128, gm.screen.M);
    for (int slots : {1, 2, 4, 8, 16})
        for (int round = 0; round < 2; ++round) {
            std::vector<DraftSlot> sp(static_cast<size_t>(slots));
            for (int j = 0; j < slots; ++j) sp[size_t(j)] = {3, 1000 + j, 2100, 0};
            CK(cudaMemcpyAsync(G.slots, sp.data(), sp.size() * sizeof(DraftSlot), cudaMemcpyHostToDevice, G.st));
            cudaGraphExec_t ge[forms];
            for (int f = 0; f < forms; ++f) {
                G.m = gm;
                if (mask[f] < 0) {
                    G.m.screen.M = 131072;
                    for (int& e : G.m.group_end) e = 1024;
                }
                CK(draft_block(G.m, G.rings, G.slots, slots, nullptr, G.scratch, G.st));
                CK(cudaStreamSynchronize(G.st));
                cudaGraph_t gr;
                CK(cudaStreamBeginCapture(G.st, cudaStreamCaptureModeGlobal));
                for (int r = 0; r < reps; ++r) {
                    if (round) CK(draft_block(G.m, G.rings, G.slots, slots, nullptr, G.scratch, G.st));
                    CK(draft_walk(G.m, G.slots, slots, G.out, G.scratch, G.st));
                }
                CK(cudaStreamEndCapture(G.st, &gr));
                CK(cudaGraphInstantiate(&ge[f], gr, 0));
                CK(cudaGraphDestroy(gr));
            }
            G.m = gm;
            std::vector<double> leg[forms];
            for (int i = 0; i < 6 * forms; ++i) {
                const int q = i % (2 * forms), f = q < forms ? q : 2 * forms - 1 - q;
                const int on = mask[f] < 0 ? 1 : mask[f];
                set_groups(G, {on, on, on, on});
                // the walk alone reads the gates of the block before it
                CK(draft_block(G.m, G.rings, G.slots, slots, nullptr, G.scratch, G.st));
                CK(cudaStreamSynchronize(G.st));
                leg[f].push_back(fix::time_ms([&] { CK(cudaGraphLaunch(ge[f], G.st)); }, 7, G.st).second * 1000 / reps);
            }
            std::printf("  %-18s %2d slot%s:", round ? "round" : "candidates + walk", slots, slots > 1 ? "s" : " ");
            for (int f = 0; f < forms; ++f) {
                std::sort(leg[f].begin(), leg[f].end());
                std::printf(" %7.1f", (leg[f][2] + leg[f][3]) / 2);
            }
            std::printf("\n");
            for (auto& g : ge) CK(cudaGraphExecDestroy(g));
        }
}

void run_speed(Gpu& G) {
    // Ring 3 full of context (2047 positions) so attention reads its worst case; ring 0 keeps the real cells.
    std::vector<DraftCommitRow> rows(32);
    std::vector<float> taps(size_t(32) * kDraftTapWidth, 0.01f);
    CK(cudaMemcpyAsync(G.taps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice, G.st));
    for (int i0 = 0; i0 < 2100; i0 += 32) {
        for (int i = 0; i < 32; ++i) rows[i] = {3, i0 + i};
        CK(cudaMemcpyAsync(G.crows, rows.data(), sizeof(DraftCommitRow) * 32, cudaMemcpyHostToDevice, G.st));
        CK(draft_commit(G.m, G.rings, G.taps, kDraftTapWidth, G.crows, 32, nullptr, nullptr, G.scratch, G.st));
        CK(cudaStreamSynchronize(G.st));   // rows is filled again for the next commit
    }
    for (int i = 0; i < 32; ++i) rows[i] = {3, 2100 + i};
    CK(cudaMemcpyAsync(G.crows, rows.data(), sizeof(DraftCommitRow) * 32, cudaMemcpyHostToDevice, G.st));
    CK(cudaStreamSynchronize(G.st));
    const double gbs = 280e9;
    const double b_block = 5.0 * 98607616 + 4096 + 8192, b_walk = 1017118720.0 + 1048576 + 107008;
    const double b_commit = 41943040.0 + 4096 + 10485760 + 1280;
    struct Case {
        const char* name;
        int slots;
        int what;   // 0 block, 1 walk (head + selector), 2 round, 3 commit, 4 commit + round, 5 commit + round in calls of 4
        double bytes;
    } cases[] = {
        {"block, 1 slot", 1, 0, b_block},           {"block, 4 slots", 4, 0, b_block},
        {"candidates + walk, 1 slot", 1, 1, b_walk}, {"candidates + walk, 4 slots", 4, 1, b_walk},
        {"commit, 8 rows", 8, 3, b_commit},          {"commit, 32 rows", 32, 3, b_commit},
        {"round (block + walk), 1 slot", 1, 2, b_block + b_walk},
        {"commit 8 + round, 1 slot", 1, 4, b_block + b_walk + b_commit},
        {"commit 32 + round, 4 slots", 4, 4, b_block + b_walk + b_commit},
        {"block, 8 slots", 8, 0, b_block},           {"candidates + walk, 8 slots", 8, 1, b_walk},
        {"commit 32 + round, 8 slots", 8, 4, b_block + b_walk + b_commit},
        {"  the same as 2 calls of 4 slots", 8, 5, 2 * (b_block + b_walk) + b_commit},
        {"block, 16 slots", 16, 0, b_block},         {"candidates + walk, 16 slots", 16, 1, b_walk},
        {"commit 32 + round, 16 slots", 16, 4, b_block + b_walk + b_commit},
        {"  the same as 4 calls of 4 slots", 16, 5, 4 * (b_block + b_walk) + b_commit},
    };
    std::vector<DraftSlot> sl(kDraftMaxSlots);
    for (int j = 0; j < kDraftMaxSlots; ++j) sl[j] = {3, 1000 + j, 2100, 0};
    CK(cudaMemcpyAsync(G.slots, sl.data(), sizeof(DraftSlot) * kDraftMaxSlots, cudaMemcpyHostToDevice, G.st));
    CK(cudaStreamSynchronize(G.st));
    std::printf("speed (graph of 5 calls; ring full: 2,047 context positions per row; byte model at 280 GB/s)\n");
    for (const Case& c : cases) {
        const int reps = 5;
        auto body = [&] {
            for (int r = 0; r < reps; ++r) {
                if (c.what == 5) {
                    CK(draft_commit(G.m, G.rings, G.taps, kDraftTapWidth, G.crows, 32, nullptr, nullptr, G.scratch, G.st));
                    for (int s0 = 0; s0 < c.slots; s0 += 4) {
                        DraftOut o{G.out.drafts + s0 * 7, G.out.q + s0 * 7};
                        CK(draft_round(G.m, G.rings, G.slots + s0, 4, nullptr, o, G.scratch, G.st));
                    }
                    continue;
                }
                if (c.what == 3 || c.what == 4)
                    CK(draft_commit(G.m, G.rings, G.taps, kDraftTapWidth, G.crows, c.what == 3 ? c.slots : (c.slots == 1 ? 8 : 32),
                                    nullptr, nullptr, G.scratch, G.st));
                if (c.what == 0 || c.what == 2 || c.what == 4)
                    CK(draft_block(G.m, G.rings, G.slots, c.what == 3 ? 1 : c.slots, nullptr, G.scratch, G.st));
                if (c.what == 1 || c.what == 2 || c.what == 4) CK(draft_walk(G.m, G.slots, c.slots, G.out, G.scratch, G.st));
            }
        };
        if (c.what == 1) {   // the walk reads h and counts made by a block
            CK(draft_block(G.m, G.rings, G.slots, c.slots, nullptr, G.scratch, G.st));
            CK(cudaStreamSynchronize(G.st));
        }
        cudaGraph_t gr;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(G.st, cudaStreamCaptureModeGlobal));
        body();
        CK(cudaStreamEndCapture(G.st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        size_t nodes = 0;
        CK(cudaGraphGetNodes(gr, nullptr, &nodes));
        auto [best, med] = fix::time_ms([&] { CK(cudaGraphLaunch(ge, G.st)); }, 7, G.st);
        const double us = med * 1000 / reps, model = c.bytes / gbs * 1e6;
        std::printf("  %-32s %8.1f us per call (best %8.1f), byte model %7.1f us (%5.1f MB): %3.0f %%, %zu kernels\n", c.name,
                    us, best * 1000 / reps, model, c.bytes / 1e6, 100 * model / us, nodes / reps);
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
    }
}

// ---------------------------------------------------------------------------------- many-row products (rows.cu)
__global__ void fill_nvfp4(uint8_t* codes, size_t nc, uint8_t* scales, size_t ns, uint32_t seed) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < nc + ns; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t h = uint32_t(i) * 2654435761u ^ seed;
        h ^= h >> 15, h *= 2246822519u, h ^= h >> 13, h *= 3266489917u, h ^= h >> 16;
        if (i < nc) codes[i] = uint8_t(h);
        else scales[i - nc] = uint8_t(0x28 + h % 32);   // finite E4M3 scales, 2^-4 .. 2^0
    }
}

// The drafter's NVFP4 shapes (fc, layer products, screen) with random codes: draft_prod_rows == prod() per row (in
// 32-row calls) bit for bit at 9..128 rows, with n_live, inside a PDL graph twice (the counters return to zero);
// then its time against prod_rows (prod() up to 32 rows, the tiles above).
void run_rows(Checks& ck, bool speed_only, const char* only) {
    struct Shape {
        const char* name;
        int M, K;
    } shapes[] = {{"kp 512x2048", 512, 2048},       {"qkv 2560x2048", 2560, 2048}, {"o 2048x2048", 2048, 2048},
                  {"gate|up 12288x2048", 12288, 2048}, {"down 2048x6144", 2048, 6144}, {"fc 2048x10240", 2048, 10240},
                  {"screen 248320x2048", 248320, 2048}, {"hotscreen 131072x2048", 131072, 2048}};
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int Rmax = kDraftRowsMax;
    uint16_t* x;
    float *y, *yr, *part;
    int *ctr, *nl;
    const size_t ymax = size_t(Rmax) * 248320;
    CK(cudaMalloc(&x, size_t(Rmax) * 10240 * 2));
    CK(cudaMalloc(&y, ymax * 4));
    CK(cudaMalloc(&yr, ymax * 4));
    CK(cudaMalloc(&ctr, 4096 * 4));
    CK(cudaMemset(ctr, 0, 4096 * 4));
    CK(cudaMalloc(&nl, 4));
    {
        std::vector<uint16_t> hx(size_t(Rmax) * 10240);
        uint32_t s = 12345;
        for (auto& v : hx) {
            s = s * 1664525u + 1013904223u;
            v = __half_as_ushort(__float2half_rn((int(s >> 9) % 2001 - 1000) / 700.0f));
        }
        CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());   // a pageable copy may land after cudaMemcpy returns; st does not wait for it
    }
    for (const Shape& sh : shapes) {
        if (only && !std::strstr(sh.name, only)) continue;
        ProdMatrix m{};
        m.fmt = WFmt::nvfp4, m.M = sh.M, m.K = sh.K, m.chains = prod_chains(WFmt::nvfp4, sh.M, sh.K), m.scale2 = 0.0123f;
        const size_t nc = size_t(sh.M) * sh.K / 2, ns = size_t(sh.M) * sh.K / 16;
        uint8_t* w;
        CK(cudaMalloc(&w, nc + ns));
        fill_nvfp4<<<48 * 16, 256, 0, st>>>(w, nc, w + nc, ns, uint32_t(sh.M * 7 + sh.K));
        m.w = w, m.s = w + nc;
        const size_t pb = draft_rows_part_bytes(m, Rmax);
        CK(cudaMalloc(&part, pb ? pb : 16));
        const int ld = sh.K;
        if (!speed_only) {
            int bad = 0, cases = 0;
            for (int R : {7, 8, 9, 14, 16, 21, 32, 40, 56, 64, 100, 128}) {
                if (sh.M > 100000 && R != 7 && R != 14 && R != 21 && R != 56 && R != 128) continue;   // screen: 5 counts
                for (int r0 = 0; r0 < R; r0 += 32)
                    CK(prod(m, XFmt::x16, x + size_t(r0) * ld, ld, yr + size_t(r0) * sh.M, sh.M, std::min(32, R - r0), nullptr, st));
                // every form that applies: 2- and 4-chain matrices at 33..64 rows all chains in a warp (the default) or
                // one chain per CTA; 8-chain matrices at 33..64 rows 1 or 4 chains per CTA
                const bool both = (m.chains == 2 || m.chains == 4) && R > 32 && R <= 64;
                const bool cl = m.chains == 8 && R > 32 && R <= 64;
                for (int form = -1; form <= (both ? 0 : -1); ++form)
                    for (int clf : {-1, 0, 1}) {
                        if (clf != -1 && !cl) continue;
                        g_draft_rows_tree = form;
                        g_draft_rows_cl = clf;
                        CK(cudaMemsetAsync(y, 0xFF, size_t(R) * sh.M * 4, st));
                        CK(draft_prod_rows(m, x, ld, y, sh.M, R, nullptr, part, ctr, st));
                        CK(cudaStreamSynchronize(st));
                        const auto a = fix::to_host(y, size_t(R) * sh.M), b = fix::to_host(yr, size_t(R) * sh.M);
                        bad += std::memcmp(a.data(), b.data(), a.size() * 4) != 0;
                        ++cases;
                    }
                g_draft_rows_tree = -1;
                g_draft_rows_cl = -1;
                for (int shape = 1; shape <= 3 && R > 64; ++shape) {   // the tile shapes (lever 20f): prod()'s bits too
                    CK(cudaMemsetAsync(y, 0xFF, size_t(R) * sh.M * 4, st));
                    CK(prod_rows_tiles(m, x, ld, y, sh.M, R, nullptr, st, true, ProdTileLaunch{shape}));
                    CK(cudaStreamSynchronize(st));
                    const auto a = fix::to_host(y, size_t(R) * sh.M), b = fix::to_host(yr, size_t(R) * sh.M);
                    bad += std::memcmp(a.data(), b.data(), a.size() * 4) != 0;
                    ++cases;
                }
            }
            // n_live 13 of 64 in a PDL graph launched twice; rows 13.. untouched
            const int live = 13;
            CK(cudaMemcpyAsync(nl, &live, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(y, 0xFF, size_t(64) * sh.M * 4, st));
            CK(cudaStreamSynchronize(st));
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            CK(draft_prod_rows(m, x, ld, y, sh.M, 64, nl, part, ctr, st));
            CK(draft_prod_rows(m, x, ld, y, sh.M, 64, nl, part, ctr, st));
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            CK(cudaGraphLaunch(ge, st));
            CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st));
            for (int r0 = 0; r0 < live; r0 += 32)
                CK(prod(m, XFmt::x16, x + size_t(r0) * ld, ld, yr + size_t(r0) * sh.M, sh.M, std::min(32, live - r0), nullptr, st));
            CK(cudaStreamSynchronize(st));
            const auto a = fix::to_host(y, size_t(64) * sh.M), b = fix::to_host(yr, size_t(live) * sh.M);
            int untouched = 0;
            for (size_t i = size_t(live) * sh.M; i < a.size(); ++i) untouched += reinterpret_cast<const uint32_t*>(a.data())[i] == 0xFFFFFFFFu;
            const bool nl_ok = std::memcmp(a.data(), b.data(), b.size() * 4) == 0 && untouched == (64 - live) * sh.M;
            std::vector<int> hc(4096);
            CK(cudaMemcpy(hc.data(), ctr, 4096 * 4, cudaMemcpyDeviceToHost));
            int nz = 0;
            for (int v : hc) nz += v != 0;
            ck.check(bad == 0 && nl_ok && nz == 0,
                     "rows %s (C %d): draft_prod_rows == prod() per row in %d of %d (row count, form) cases (7..128); "
                     "n_live 13 of 64 in a PDL graph %s; counters back to 0: %s",
                     sh.name, m.chains, cases - bad, cases, nl_ok ? "equal, rows 13.. untouched" : "DIFFER", nz ? "no" : "yes");
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(gr));
        }
        // The screens: draft_screen_rows (lever 20h) on the tiles with the keys in their epilogue (g_draft_screen_tiles
        // -1, above 64 rows) against the staged rows kernel (0). Without running maxima the keys and every y equal;
        // with them (zeroed) the keys, the maxima and every y of a chunk at or above the row's final bound (the ones
        // the pick may read; which others a form skips depends on the CTAs' order); rows past n_live untouched.
        const int nch = sh.M / 128;
        uint32_t *ckd = nullptr, *rund = nullptr;
        if (sh.M > 100000) {
            CK(cudaMalloc(&ckd, size_t(2) * Rmax * nch * 4));
            CK(cudaMalloc(&rund, size_t(2) * Rmax * 32 * 4));
        }
        if (!speed_only && sh.M > 100000) {
            int sbad = 0, scases = 0;
            size_t kept = 0, all = 0;
            for (int R : {72, 112, 128})
                for (int live : {-1, R - 20, 28})
                    for (int wr = 0; wr < 2; ++wr) {
                        if (live >= 0) CK(cudaMemcpyAsync(nl, &live, 4, cudaMemcpyHostToDevice, st));
                        float* yy[2] = {yr, y};
                        for (int f = 0; f < 2; ++f) {
                            g_draft_screen_tiles = f ? -1 : 0;
                            uint32_t* c = ckd + size_t(f) * Rmax * nch;
                            uint32_t* rr = rund + size_t(f) * Rmax * 32;
                            CK(cudaMemsetAsync(yy[f], 0xFF, size_t(R) * sh.M * 4, st));
                            CK(cudaMemsetAsync(c, 0xFF, size_t(R) * nch * 4, st));
                            CK(cudaMemsetAsync(rr, 0, size_t(R) * 32 * 4, st));
                            CK(draft_screen_rows(m, x, ld, yy[f], sh.M, R, live >= 0 ? nl : nullptr, c, nch, st, true,
                                                 wr ? rr : nullptr));
                        }
                        g_draft_screen_tiles = -1;
                        CK(cudaStreamSynchronize(st));
                        const auto ya = fix::to_host(reinterpret_cast<const uint32_t*>(yr), size_t(R) * sh.M);
                        const auto yb = fix::to_host(reinterpret_cast<const uint32_t*>(y), size_t(R) * sh.M);
                        const auto ca = fix::to_host(ckd, size_t(R) * nch), cb = fix::to_host(ckd + size_t(Rmax) * nch, size_t(R) * nch);
                        const auto ra = fix::to_host(rund, size_t(R) * 32), rb = fix::to_host(rund + size_t(Rmax) * 32, size_t(R) * 32);
                        bool ok = ca == cb && ra == rb;
                        const int n = live >= 0 ? live : R;
                        if (!wr) ok = ok && ya == yb;
                        else
                            for (int r = 0; r < R && ok; ++r) {
                                uint32_t lb = 0xffffffffu;
                                for (int q = 0; q < 32; ++q) lb = std::min(lb, ra[size_t(r) * 32 + q]);
                                for (int c = 0; c < nch && ok; ++c) {
                                    const bool must = r < n && ca[size_t(r) * nch + c] >= lb;
                                    if (r < n) kept += must, ++all;
                                    if (!must && r < n) continue;
                                    const size_t o = size_t(r) * sh.M + size_t(c) * 128;
                                    ok = std::memcmp(ya.data() + o, yb.data() + o, 128 * 4) == 0 &&
                                         (r < n ? ya[o] != 0xFFFFFFFFu : ya[o] == 0xFFFFFFFFu);
                                }
                            }
                        sbad += !ok;
                        ++scases;
                    }
            ck.check(sbad == 0, "screen %s: draft_screen_rows tiles (lever 20h) == staged rows in %d of %d cases (72, 112, "
                     "128 rows, n_live R - 20 and 28, without / with running maxima: keys, maxima, y; %.1f %% of the chunks at or above "
                     "the final bound)", sh.name, scases - sbad, scases, all ? 100.0 * kept / all : 0.0);
        }
        // speed: a graph of 8 calls each, median of 7
        const double bytes = double(nc + ns);
        std::printf("  %-20s C %d  %6.2f MB:", sh.name, m.chains, bytes / 1e6);
        // 8-chain matrices at 33..64 rows also time 1 and 4 chains per CTA (lever 18b)
        for (int R : {7, 8, 14, 16, 21, 24, 32, 48, 56, 64, 112, 128}) {
            const bool cl = m.chains == 8 && R > 32 && R <= 64;
            // above 64 rows (9..16 drafted slots, lever 20f) also the tile shapes 2 (128 x 64) and 3 (128 x 128)
            const bool shapes = R > 64;
            double us[4] = {0, 0, 0, 0};
            for (int which = 0; which < (cl || shapes ? 4 : 2); ++which) {
                g_draft_rows_cl = which >= 2 && cl ? which - 2 : -1;
                cudaGraph_t gr;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int r = 0; r < 8; ++r) {
                    if (which == 0) CK(prod_rows(m, XFmt::x16, x, ld, yr, sh.M, R, nullptr, st));
                    else if (which >= 2 && shapes) CK(prod_rows_tiles(m, x, ld, yr, sh.M, R, nullptr, st, true, ProdTileLaunch{which}));
                    else CK(draft_prod_rows(m, x, ld, y, sh.M, R, nullptr, part, ctr, st));
                }
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                const auto [best, med] = fix::time_ms([&] { CK(cudaGraphLaunch(ge, st)); }, 7, st);
                us[which] = med * 1000 / 8;
                (void)best;
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(gr));
            }
            g_draft_rows_tree = -1;
            g_draft_rows_cl = -1;
            if (cl || shapes) std::printf("  %d: %.1f/%.1f/%.1f/%.1f", R, us[0], us[1], us[2], us[3]);
            else std::printf("  %d: %.1f/%.1f", R, us[0], us[1]);
        }
        std::printf(" us (prod_rows / draft_prod_rows [/ 1 / 4 chains per CTA at 33..64 rows; / tile shapes 2, 3 above 64 "
                    "rows]); byte model at 280 GB/s %.1f us\n", bytes / 280e9 * 1e6);
        if (ckd) {   // draft_screen_rows: staged rows / tiles with the keys (lever 20h); every y, then the engine's form
                     // (running maxima zeroed before each call: the stores below the bound skipped)
            std::printf("  %-20s screen with keys:", sh.name);
            const int cases2[][2] = {{72, 72}, {112, 28}, {112, 56}, {112, 84}, {112, 112}, {128, 128}};
            for (const auto& cs : cases2) {
                const int R = cs[0];
                if (cs[1] < R) CK(cudaMemcpyAsync(nl, &cs[1], 4, cudaMemcpyHostToDevice, st));
                const int* nlp = cs[1] < R ? nl : nullptr;
                double us[4];
                for (int which = 0; which < 4; ++which) {
                    g_draft_screen_tiles = which & 1 ? -1 : 0;
                    const bool wr = which >= 2;
                    cudaGraph_t gr;
                    cudaGraphExec_t ge;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                    for (int r = 0; r < 8; ++r) {
                        if (wr) CK(cudaMemsetAsync(rund, 0, size_t(R) * 32 * 4, st));
                        CK(draft_screen_rows(m, x, ld, y, sh.M, R, nlp, ckd, nch, st, true, wr ? rund : nullptr));
                    }
                    CK(cudaStreamEndCapture(st, &gr));
                    CK(cudaGraphInstantiate(&ge, gr, 0));
                    const auto [best, med] = fix::time_ms([&] { CK(cudaGraphLaunch(ge, st)); }, 7, st);
                    us[which] = med * 1000 / 8;
                    (void)best;
                    CK(cudaGraphExecDestroy(ge));
                    CK(cudaGraphDestroy(gr));
                }
                std::printf("  %d of %d: %.1f/%.1f, maxima %.1f/%.1f", cs[1], R, us[0], us[1], us[2], us[3]);
            }
            g_draft_screen_tiles = -1;
            std::printf(" us (staged / tiles)\n");
            CK(cudaFree(ckd));
            CK(cudaFree(rund));
        }
        CK(cudaFree(part));
        CK(cudaFree(w));
    }
    // The hot screen in 2-bit codes (prod.h ProdMatrix::code_bits, what draft_screen_build writes): the same values as
    // NVFP4 codes and packed, every form of the drafter's walk (prod() at 7 and 14 rows, the staged rows with their keys
    // above) equal bit for bit, then both times.
    if (!only || std::strstr("hotscreen 2-bit", only)) {
        const int M = 131072, K = 2048, nch = M / 128;
        const size_t nc = size_t(M) * K / 2, ns = size_t(M) * K / 16;
        std::vector<uint8_t> hc(nc), hp(nc / 2);
        uint64_t s = 99;
        for (auto& v : hc) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            const uint32_t r = uint32_t(s >> 40);
            v = uint8_t((r & 1 ? 7 : 4) | (r & 2) << 2 | ((r & 4 ? 7 : 4) | (r & 8)) << 4);
        }
        ck.check(prod_pack2(hc.data(), M, K, hp.data()), "hot screen: the 2-bit values pack");
        uint8_t* w[2];
        uint32_t* c[2];
        CK(cudaMalloc(&w[0], nc + ns));
        CK(cudaMalloc(&w[1], nc / 2 + ns));
        for (auto& p : c) CK(cudaMalloc(&p, size_t(Rmax) * nch * 4));
        fill_nvfp4<<<48 * 16, 256, 0, st>>>(w[0], nc, w[0] + nc, ns, 77u);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(w[0], hc.data(), nc, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(w[1], hp.data(), nc / 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(w[1] + nc / 2, w[0] + nc, ns, cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
        ProdMatrix m[2];
        for (int f = 0; f < 2; ++f) {
            m[f] = ProdMatrix{WFmt::nvfp4, M, K, 1, w[f], w[f] + (f ? nc / 2 : nc), 0.0123f};
            m[f].code_bits = f ? 2 : 4;
        }
        auto call = [&](int f, int R, const int* nlp, float* out, uint32_t* run, bool loop) {
            if (loop) CK(prod_rows(m[f], XFmt::x16, x, K, out, M, R, nlp, st));
            else CK(draft_screen_rows(m[f], x, K, out, M, R, nlp, c[f], nch, st, true, run));
        };
        if (!speed_only) {
            int bad = 0, cases = 0;
            for (int R : {7, 14, 21, 28, 35, 42, 49, 56, 63, 77, 112, 128})
                for (int live : {R, R - 3, -R}) {   // -R: the 2-bit form on prod()'s loop (up to 32 rows), the tiles
                    if (live < 0 && R > 32 && R <= 64) continue;
                    const bool loop = live < 0 && R <= 32;
                    g_draft_screen_tiles = live < 0 ? -1 : 0;
                    if (live < 0) live = R;
                    if (live < R) CK(cudaMemcpyAsync(nl, &live, 4, cudaMemcpyHostToDevice, st));
                    float* yy[2] = {yr, y};
                    for (int f = 0; f < 2; ++f) {
                        CK(cudaMemsetAsync(yy[f], 0xFF, size_t(R) * M * 4, st));
                        CK(cudaMemsetAsync(c[f], 0xFF, size_t(R) * nch * 4, st));
                        call(f, R, live < R ? nl : nullptr, yy[f], nullptr, f && loop);
                    }
                    g_draft_screen_tiles = -1;
                    CK(cudaStreamSynchronize(st));
                    const auto a = fix::to_host(reinterpret_cast<const uint32_t*>(yr), size_t(R) * M);
                    const auto b = fix::to_host(reinterpret_cast<const uint32_t*>(y), size_t(R) * M);
                    bad += a != b || a[0] == 0xFFFFFFFFu ||
                           (!loop && fix::to_host(c[0], size_t(R) * nch) != fix::to_host(c[1], size_t(R) * nch));
                    ++cases;
                }
            ck.check(bad == 0, "hot screen in 2-bit codes == the same values as NVFP4 in %d of %d (rows, live) cases (y and keys)",
                     cases - bad, cases);
        }
        std::printf("  hot screen, NVFP4 (%.0f MB) / 2-bit codes (%.0f MB), us per call, loop (above 64 rows: tiles) | staged rows with keys:", (nc + ns) / 1e6, (nc / 2 + ns) / 1e6);
        for (int R : {7, 14, 28, 56, 112}) {
            double us[4] = {};
            for (int k = R > 32 && R <= 64 ? 2 : 0; k < 4; ++k) {   // k < 2: the loop, above 64 rows the tiles
                g_draft_screen_tiles = k < 2 ? -1 : 0;
                cudaGraph_t gr;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int r = 0; r < 8; ++r) {
                    CK(cudaMemsetAsync(ctr, 0, size_t(R) * 32 * 4, st));
                    call(k & 1, R, nullptr, y, reinterpret_cast<uint32_t*>(ctr), k < 2 && R <= 32);
                }
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                us[k] = fix::time_ms([&] { CK(cudaGraphLaunch(ge, st)); }, 7, st).second * 1000 / 8;
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(gr));
            }
            std::printf("  %d: %.1f/%.1f | %.1f/%.1f", R, us[0], us[1], us[2], us[3]);
        }
        g_draft_screen_tiles = -1;
        std::printf("\n");
        for (void* p : {static_cast<void*>(w[0]), static_cast<void*>(w[1]), static_cast<void*>(c[0]), static_cast<void*>(c[1])}) CK(cudaFree(p));
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
    CK(cudaFree(yr));
    CK(cudaFree(ctr));
    CK(cudaFree(nl));
    CK(cudaStreamDestroy(st));
}

// ---------------------------------------------------------------------------------- hot selection (draft_hot_select)
// Random rows with many ties (values on a coarse grid, +0 and -0, rows of one value) at every T the engine can use
// (1,024 .. 247,936, all three register sizes) against a CPU sort by (value desc, row asc; -0 below +0), id lists equal
// in order; then its time at 7 / 28 / 112 rows of 131,072 (median of graphs of 8 calls).
void run_hotsel(Checks& ck) {
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int Tmax = 247936, Rmax = 112;
    float* z;
    int *sid, *hot, *nr;
    CK(cudaMalloc(&z, size_t(Rmax) * Tmax * 4));
    CK(cudaMalloc(&sid, Rmax * kDraftScreenK * 4));
    CK(cudaMalloc(&hot, Tmax * 4));
    CK(cudaMalloc(&nr, 4));
    std::vector<int> hh(Tmax);
    for (int i = 0; i < Tmax; ++i) hh[i] = 3 * i + 7;
    // on st, as everything draft_hot_select reads or writes: st does not wait for the default stream (see Gpu::st)
    CK(cudaMemcpyAsync(hot, hh.data(), Tmax * 4, cudaMemcpyHostToDevice, st));
    auto key = [](float f) {
        uint32_t b;
        std::memcpy(&b, &f, 4);
        return b & 0x80000000u ? ~b : b | 0x80000000u;
    };
    uint32_t s = 777;
    auto rnd = [&] { return s = s * 1664525u + 1013904223u; };
    int bad = 0, cases = 0, ordered = 0;
    // draft_hot_pick (lever 18b) on the same rows, from chunk keys made here, with extras on some rows: the same ids in
    // the same order as the CPU (and as draft_hot_select given the same extras)
    uint32_t* ckd;
    float* xz;
    int *xid, *xn, *sid2, *gon;
    CK(cudaMalloc(&gon, 3 * 4));
    CK(cudaMalloc(&ckd, size_t(Rmax) * 2048 * 4));
    CK(cudaMalloc(&xz, size_t(Rmax) * kDraftExtra * 4));
    CK(cudaMalloc(&xid, size_t(Rmax) * kDraftExtra * 4));
    CK(cudaMalloc(&xn, Rmax * 4));
    CK(cudaMalloc(&sid2, Rmax * kDraftScreenK * 4));
    int pbad = 0, pcases = 0, pvs = 0;
    for (int T : {1024, 1152, 65536, 98304, 131072, 131200, 247936}) {
        const int R = T > 131072 ? 9 : 21;
        std::vector<float> hz(size_t(R) * T);
        for (int r = 0; r < R; ++r) {
            float* zr = hz.data() + size_t(r) * T;
            for (int i = 0; i < T; ++i) {
                const uint32_t u = rnd();
                switch (r % 7) {
                case 0: zr[i] = (int(u >> 8) % 200001 - 100000) * 1e-4f; break;                  // mostly distinct
                case 1: zr[i] = float(int(u >> 8) % 41 - 20) * 0.5f; break;                      // coarse grid: many ties
                case 2: zr[i] = (u >> 30) == 0 ? 0.f : (u >> 30) == 1 ? -0.f : -1.f; break;      // +0 / -0 ties, thousands
                case 3: zr[i] = 2.5f; break;                                                     // one value
                case 4: zr[i] = (u >> 31) ? -0.f : -3.f; break;                                  // -0 the largest
                case 5: zr[i] = float(int(u >> 8) % 3); zr[i] = i % 977 == 0 ? 9.f : zr[i]; break;
                default: zr[i] = std::ldexp(float(int(u >> 12) % 1000), int(u % 40) - 20) * ((u >> 11) & 1 ? 1 : -1);
                }
            }
        }
        CK(cudaMemcpyAsync(z, hz.data(), hz.size() * 4, cudaMemcpyHostToDevice, st));
        for (int live : {R, R - 2}) {
            CK(cudaMemcpyAsync(nr, &live, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(sid, 0xFF, Rmax * kDraftScreenK * 4, st));
            CK(draft_hot_select(z, T, R, nr, hot, sid, st));
            CK(cudaStreamSynchronize(st));
            std::vector<int> got = fix::to_host(sid, size_t(R) * kDraftScreenK);
            std::vector<int> idx(T);
            for (int r = 0; r < R; ++r) {
                ++cases;
                const float* zr = hz.data() + size_t(r) * T;
                for (int i = 0; i < T; ++i) idx[i] = i;
                std::partial_sort(idx.begin(), idx.begin() + kDraftScreenK, idx.end(), [&](int a, int b) {
                    const uint32_t ka = key(zr[a]), kb = key(zr[b]);
                    return ka > kb || (ka == kb && a < b);
                });
                std::vector<int> want(kDraftScreenK, -1), have(got.begin() + size_t(r) * kDraftScreenK,
                                                               got.begin() + size_t(r + 1) * kDraftScreenK);
                if (r < live)
                    for (int j = 0; j < kDraftScreenK; ++j) want[j] = hh[idx[j]];
                ordered += have == want;
                std::sort(want.begin(), want.end());
                std::sort(have.begin(), have.end());
                bad += have != want;
            }
        }
        if (T < 4096) continue;   // the pick needs 32 chunks of 128
        const int G = T / 128;
        std::vector<uint32_t> hck(size_t(R) * 2048, 0u);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < G; ++c) {
                uint32_t m = 0;
                for (int i = 0; i < 128; ++i) m = std::max(m, key(hz[size_t(r) * T + c * 128 + i]));
                hck[size_t(r) * 2048 + c] = m;
            }
        CK(cudaMemcpyAsync(ckd, hck.data(), hck.size() * 4, cudaMemcpyHostToDevice, st));
        // extras: row r gets (r * 37) % 513 of them (0 .. 512), values from the row's own value set (ties with the
        // screen's ids: those win), ids 1,000,000 + j
        std::vector<int> hxn(R), hxid(size_t(R) * kDraftExtra);
        std::vector<float> hxz(size_t(R) * kDraftExtra);
        for (int r = 0; r < R; ++r) {
            hxn[r] = (r * 37) % 513;
            for (int j = 0; j < kDraftExtra; ++j) {
                hxid[size_t(r) * kDraftExtra + j] = 1000000 + j;
                hxz[size_t(r) * kDraftExtra + j] = hz[size_t(r) * T + (rnd() % T)] * (j % 3 == 0 ? 1.5f : 1.f);
            }
        }
        CK(cudaMemcpyAsync(xn, hxn.data(), R * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(xid, hxid.data(), hxid.size() * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(xz, hxz.data(), hxz.size() * 4, cudaMemcpyHostToDevice, st));
        // the last variant: script groups (README), the rows of slot r / 7 drawing from other chunks each
        DraftGroups gr{};
        for (int g = 0; g < kDraftGroups; ++g) gr.end[g] = G * (g + 1) / kDraftGroups;
        const int on[3] = {1, 1 | 4 | 32, 1 | 2 | 64};
        CK(cudaMemcpyAsync(gon, on, sizeof on, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        gr.on = gon;
        auto drawn = [&](int r, int i, bool grouped) {
            if (!grouped || i >= T) return true;
            int g = 0;
            while (i / 128 >= gr.end[g]) ++g;
            return (on[r / 7] >> g & 1) != 0;
        };
        for (int ex = 0; ex < 3; ++ex)
            for (int live : {R, R - 2}) {
                const DraftGroups* gp = ex == 2 ? &gr : nullptr;
                CK(cudaMemcpyAsync(nr, &live, 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemsetAsync(sid, 0xFF, Rmax * kDraftScreenK * 4, st));
                CK(cudaMemsetAsync(sid2, 0xFF, Rmax * kDraftScreenK * 4, st));
                CK(draft_hot_pick(z, T, ckd, 2048, R, nr, hot, sid, st, true, ex ? xz : nullptr, ex ? xid : nullptr,
                                  ex ? xn : nullptr, gp));
                CK(draft_hot_select(z, T, R, nr, hot, sid2, st, true, ex ? xz : nullptr, ex ? xid : nullptr, ex ? xn : nullptr, gp));
                CK(cudaStreamSynchronize(st));
                const std::vector<int> got = fix::to_host(sid, size_t(R) * kDraftScreenK);
                const std::vector<int> old = fix::to_host(sid2, size_t(R) * kDraftScreenK);
                pvs += std::memcmp(got.data(), old.data(), got.size() * 4) == 0;
                std::vector<int> idx;
                for (int r = 0; r < R; ++r) {
                    ++pcases;
                    const float* zr = hz.data() + size_t(r) * T;
                    const int nx = ex ? hxn[r] : 0;
                    idx.clear();
                    for (int i = 0; i < T + nx; ++i)
                        if (drawn(r, i, ex == 2)) idx.push_back(i);
                    auto val = [&](int i) { return i < T ? zr[i] : hxz[size_t(r) * kDraftExtra + i - T]; };
                    std::partial_sort(idx.begin(), idx.begin() + kDraftScreenK, idx.end(), [&](int a, int b) {
                        const uint32_t ka = key(val(a)), kb = key(val(b));
                        return ka > kb || (ka == kb && a < b);
                    });
                    std::vector<int> want(kDraftScreenK, -1), have(got.begin() + size_t(r) * kDraftScreenK,
                                                                   got.begin() + size_t(r + 1) * kDraftScreenK);
                    if (r < live)
                        for (int j = 0; j < kDraftScreenK; ++j)
                            want[j] = idx[j] < T ? hh[idx[j]] : hxid[size_t(r) * kDraftExtra + idx[j] - T];
                    pbad += have != want;
                }
            }
    }
    ck.check(pbad == 0 && pvs == 30, "hot pick from chunk keys: %d of %d rows the same 32 ids in the CPU order (T 65,536 .. "
             "247,936, ties, +-0, one value per row, n_live, extras 0..512, script groups); equal to draft_hot_select in %d of 30 calls",
             pcases - pbad, pcases, pvs);
    ck.check(bad == 0, "hot selection: %d of %d rows the same 32 ids as the CPU order (T 1,024 .. 247,936, ties, +-0, "
             "n_live; %d of them also in its order)", cases - bad, cases, ordered);
    // speed on rows of mostly distinct values (the last T's rows of kind 0, repeated), chunk keys made on the host
    {
        const int T = 131072, G = T / 128;
        std::vector<float> hz(size_t(Rmax) * T);
        for (auto& v : hz) v = (int(rnd() >> 8) % 200001 - 100000) * 1e-4f;
        std::vector<uint32_t> hck(size_t(Rmax) * 2048, 0u);
        for (int r = 0; r < Rmax; ++r)
            for (int c = 0; c < G; ++c) {
                uint32_t m = 0;
                for (int i = 0; i < 128; ++i) m = std::max(m, key(hz[size_t(r) * T + c * 128 + i]));
                hck[size_t(r) * 2048 + c] = m;
            }
        CK(cudaMemcpyAsync(z, hz.data(), hz.size() * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(ckd, hck.data(), hck.size() * 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
    }
    for (int pick = 0; pick < 2; ++pick) {
        std::printf("  hot %s speed, T 131,072:", pick ? "pick (chunk keys)" : "selection");
        for (int R : {7, 28, 56, 112}) {
            CK(cudaMemcpyAsync(nr, &R, 4, cudaMemcpyHostToDevice, st));
            CK(cudaStreamSynchronize(st));
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int r = 0; r < 8; ++r)
                CK(pick ? draft_hot_pick(z, 131072, ckd, 2048, R, nr, hot, sid, st) : draft_hot_select(z, 131072, R, nr, hot, sid, st));
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            const auto [best, med] = fix::time_ms([&] { CK(cudaGraphLaunch(ge, st)); }, 7, st);
            std::printf("  %d rows %.1f us (best %.1f)", R, med * 1000 / 8, best * 1000 / 8);
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(gr));
        }
        std::printf("\n");
    }
    CK(cudaFree(ckd));
    CK(cudaFree(xz));
    CK(cudaFree(xid));
    CK(cudaFree(xn));
    CK(cudaFree(sid2));
    CK(cudaFree(gon));
    CK(cudaFree(z));
    CK(cudaFree(sid));
    CK(cudaFree(hot));
    CK(cudaFree(nr));
    CK(cudaStreamDestroy(st));
}

// dump <file>: the round's outputs (h, candidates, head values, g, path, drafts, q) of fixed cases for every drafter
// form (16-bit with the screen, fast, fast with the hot vocabulary 131,072) into one file, to compare two builds bit
// for bit. Ring 0: the fixture's real taps (158 positions); ring 1: the same taps repeated to position 2,399 (window
// cut, ring wrap).
void run_dump(Gpu& G, const fix::Fixture& fx, const DraftModel& ms, const char* path) {
    const auto& taps = fx.get("taps");
    const int T = int(taps.dims[0]);
    const float* tp = taps.as<float>();
    std::vector<int> pos(2400);
    for (int i = 0; i < 2400; ++i) pos[i] = i;
    std::vector<float> rep(size_t(2400) * kDraftTapWidth);
    for (int i = 0; i < 2400; ++i) std::memcpy(rep.data() + size_t(i) * kDraftTapWidth, tp + size_t(i % T) * kDraftTapWidth, kDraftTapWidth * 4);
    CK(draft_rings_clear(G.rings, -1, G.st));
    commit_rows(G, tp, kDraftTapWidth, pos.data(), 0, T, nullptr, 32);
    commit_rows(G, rep.data(), kDraftTapWidth, pos.data(), 1, 2400, nullptr, 32);
    const int* anc = fx.get("real_anchor").as<int>();
    const int* rp = fx.get("real_pos").as<int>();
    std::vector<std::vector<DraftSlot>> sets = {
        {{0, anc[0], rp[0], 0}, {0, anc[1], rp[1], 0}, {0, anc[2], rp[2], 0}, {0, anc[3], rp[3], 0}},
        {{1, anc[0], 2392, 0}, {1, anc[1], 2200, 300}, {1, anc[2], 1500, 0}, {1, anc[3], 700, 650}},
        {{1, anc[1], 2392, 0}},
        {{0, anc[2], rp[2], 0}},
    };
    FILE* f = std::fopen(path, "wb");
    if (!f) std::exit(1);
    auto put = [&](const RoundResult& r) {
        auto wf = [&](const std::vector<float>& v) { std::fwrite(v.data(), 4, v.size(), f); };
        auto wi = [&](const std::vector<int>& v) { std::fwrite(v.data(), 4, v.size(), f); };
        wf(r.h), wi(r.cand), wf(r.un), wf(r.g), wf(r.path), wi(r.drafts), wf(r.q);
    };
    G.m = ms;
    for (const auto& sl : sets) put(run_round(G, sl));
    CK(draft_compress(G.m, G.scratch, G.st));
    for (const auto& sl : sets) put(run_round(G, sl));
    void* hbuf = nullptr;
    CK(cudaMalloc(&hbuf, draft_screen_bytes(131072)));
    DraftModel mh = G.m;
    CK(draft_screen_build(mh, hbuf, G.st, 131072));
    CK(cudaStreamSynchronize(G.st));
    G.m = mh;
    for (const auto& sl : sets) put(run_round(G, sl));
    std::fclose(f);
    std::printf("dump written: %s\n", path);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "rows" || mode == "rowspeed") {
        Checks ck;
        run_rows(ck, mode == "rowspeed", argc > 2 ? argv[2] : nullptr);
        std::printf("%s: %d checks, %d failed\n", ck.failed ? "FAIL" : "PASS", ck.run, ck.failed);
        return ck.failed ? 1 : 0;
    }
    if (mode == "hotsel") {
        Checks ck;
        run_hotsel(ck);
        std::printf("%s: %d checks, %d failed\n", ck.failed ? "FAIL" : "PASS", ck.run, ck.failed);
        return ck.failed ? 1 : 0;
    }
    fix::Fixture fx;
    if (!fx.load(FP4_REPO_DIR "/tests/kern/draft/data/draft_cases.bin")) {
        std::fprintf(stderr, "cannot read tests/kern/draft/data/draft_cases.bin (python -I -B tools/ref/drafter_ref.py fixture)\n");
        return 1;
    }
    Loaded L;
    if (!load(L)) {
        std::fprintf(stderr, "cannot load the drafter / lm_head / embedding\n");
        return 1;
    }
    Gpu G;
    G.m = draft_model(L.w);
    G.m.scratch_slots = kDraftMaxSlots;   // one scratch for passes of up to 16 slots
    G.rings.count = 4;
    CK(cudaMalloc(&G.rings.kv, kDraftRingKvBytes * 4));
    CK(cudaMalloc(&G.rings.tag, kDraftRingTagBytes * 4));
    CK(cudaMalloc(&G.scratch, draft_scratch_bytes(kDraftMaxSlots)));
    CK(cudaStreamCreateWithFlags(&G.st, cudaStreamNonBlocking));
    CK(cudaMalloc(&G.slots, sizeof(DraftSlot) * kDraftMaxSlots));
    CK(cudaMalloc(&G.crows, sizeof(DraftCommitRow) * kDraftMaxCommit));
    CK(cudaMalloc(&G.ring_end, 16));
    CK(cudaMalloc(&G.n_live, 4));
    CK(cudaMalloc(&G.groups_on, 4 * 4));
    CK(cudaMalloc(&G.taps, size_t(kDraftMaxCommit) * kDraftTapWidth * 4));
    CK(cudaMalloc(&G.out.drafts, 4 * 7 * kDraftMaxSlots));
    CK(cudaMalloc(&G.out.q, 4 * 7 * kDraftMaxSlots));
    CK(draft_rings_clear(G.rings, -1, G.st));
    CK(cudaMemsetAsync(G.rings.kv, 0, kDraftRingKvBytes * 4, G.st));   // on st: the commits that write kv run there
    std::printf("scratch %.1f MB, rings 4 x %.2f MB\n", draft_scratch_bytes(kDraftMaxSlots) / 1e6, (kDraftRingKvBytes + kDraftRingTagBytes) / 1e6);
    Checks ck;
    if (mode == "all" || mode == "check") run_checks(G, fx, ck);
    if (mode == "all" || mode == "check" || mode == "wide") run_wide_checks(G, fx, ck, "16-bit drafter");
    if (mode == "all" || mode == "speed") run_speed(G);
    // the candidate screen
    void* sbuf = nullptr;
    CK(cudaMalloc(&sbuf, draft_screen_bytes()));
    DraftModel ms = G.m;
    {
        const auto t0 = std::chrono::steady_clock::now();
        CK(draft_screen_build(ms, sbuf, G.st));
        CK(cudaStreamSynchronize(G.st));
        std::printf("screen: %.1f MB, built in %.0f ms, scale2 %.3e\n", draft_screen_bytes() / 1e6,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), ms.screen.scale2);
    }
    if (mode == "dump") {
        run_dump(G, fx, ms, argc > 2 ? argv[2] : "draft_dump.bin");
        return 0;
    }
    if (mode == "all" || mode == "check") run_screen_checks(G, fx, ck, ms);
    if (mode == "all" || mode == "check") run_tc_checks(G, fx, ck);
    G.m = ms;
    if (mode == "all" || mode == "check" || mode == "wide") run_wide_checks(G, fx, ck, "with the screen");
    if (mode == "all" || mode == "speed") {
        std::printf("with the candidate screen:\n");
        run_speed(G);
    }
    // the drafter's own matrices in NVFP4 (in place: the BF16 weights are gone afterwards)
    std::vector<DraftSlot> real(4);
    for (int j = 0; j < 4; ++j) real[j] = {0, fx.get("real_anchor").as<int>()[j], fx.get("real_pos").as<int>()[j], 0};
    RoundResult bf;
    if (mode == "all" || mode == "check") bf = run_round(G, real);   // ring 0 holds the real taps' cells (run_checks)
    CK(draft_compress(G.m, G.scratch, G.st));
    if (mode == "all" || mode == "check") run_fp4_checks(G, fx, ck, bf);
    if (mode == "all" || mode == "check" || mode == "commit" || mode == "commitspeed" || mode == "windowspeed")
        run_commit_rows(G, fx, ck, mode == "commitspeed" ? 1 : mode == "windowspeed" ? 2 : 0);
    if (mode == "all" || mode == "check" || mode == "wide") run_wide_checks(G, fx, ck, "fast drafter (screen, NVFP4, tensor-core attention)");
    if (mode == "all" || mode == "speed" || mode == "speed4" || mode == "hot") {
        std::printf("with the candidate screen and the NVFP4 drafter:\n");
        run_speed(G);
    }
    if (mode == "many") {   // lever 20f: kern_draft_tests many [ids] (default 131,072, the engine's hot screen)
        const int hv = argc > 2 ? std::atoi(argv[2]) : 131072;
        {   // ring 0: the real taps' cells (as run_checks), so the blocks read context and the full screen's
            // candidates (the extras of run_many) are those of the checked rounds
            const auto& taps = fx.get("taps");
            std::vector<int> pos(taps.dims[0]);
            for (size_t i = 0; i < pos.size(); ++i) pos[i] = int(i);
            commit_rows(G, taps.as<float>(), kDraftTapWidth, pos.data(), 0, int(pos.size()), nullptr, 32);
        }
        // the full screen's values for run_many's 16 slots
        std::vector<DraftSlot> sl(kDraftMaxSlots);
        for (int j = 0; j < kDraftMaxSlots; ++j)
            sl[j] = {0, fx.get("real_anchor").as<int>()[j % 4] + j / 4, fx.get("real_pos").as<int>()[j % 4] - 3 * (j / 4), 0};
        (void)run_round(G, sl);
        const std::vector<float> z = fix::to_host(draft_debug(G.scratch, G.m.scratch_slots).z, size_t(kDraftMaxSlots) * 7 * kHeadVocab);
        const DraftModel full = G.m;
        // bits on a small hot screen too: with 131,072 ids the full screen's 32 best of every row are all in the hot
        // set, so extras never win a place; with 16,384 they do
        for (const int n : {16384, hv}) {
            void* hbuf = nullptr;
            CK(cudaMalloc(&hbuf, draft_screen_bytes(n)));
            DraftModel mh = full;
            CK(draft_screen_build(mh, hbuf, G.st, n));
            CK(cudaStreamSynchronize(G.st));
            const std::vector<int> ids = core_ids(mh);
            // the extras of run_many: the 300 ids outside group 0 that the full screen scores highest in any row
            std::vector<std::pair<float, int>> best;
            for (int id = 0; id < kHeadVocab; ++id) {
                if (std::binary_search(ids.begin(), ids.end(), id)) continue;
                float v = -INFINITY;
                for (int r = 0; r < kDraftMaxSlots * 7; ++r) v = std::max(v, z[size_t(r) * kHeadVocab + id]);
                best.push_back({v, id});
            }
            std::partial_sort(best.begin(), best.begin() + 300, best.end(), std::greater<>());
            std::vector<int> xs;
            for (int i = 0; i < 300; ++i) xs.push_back(best[size_t(i)].second);
            G.m = mh;
            run_many(G, fx, ck, xs, n == hv);
            G.m = full;
            CK(cudaFree(hbuf));
        }
    }
    if (mode == "all" || mode == "hot") {   // hot vocabulary (README "Hot vocabulary"): kern_draft_tests hot [ids]
        const int hv = mode == "hot" && argc > 2 ? std::atoi(argv[2]) : 98304;
        const RoundResult full = run_round(G, real);
        void* hbuf = nullptr;
        CK(cudaMalloc(&hbuf, draft_screen_bytes(hv)));
        DraftModel mh = G.m;
        CK(draft_screen_build(mh, hbuf, G.st, hv));
        CK(cudaStreamSynchronize(G.st));
        const std::vector<int> ids = core_ids(mh);
        const DraftModel keep = G.m;
        G.m = mh;
        set_groups(G, {1, 1, 1, 1});
        const RoundResult hot = run_round(G, real);
        int cand_in = 0, cand_n = 0, same = 0, full_in = 0;
        for (size_t i = 0; i < hot.cand.size(); ++i, ++cand_n)
            cand_in += std::binary_search(ids.begin(), ids.end(), hot.cand[i]);
        for (size_t i = 0; i < full.drafts.size(); ++i) {
            same += hot.drafts[i] == full.drafts[i];
            full_in += std::binary_search(ids.begin(), ids.end(), full.drafts[i]);
        }
        ck.check(cand_in == cand_n && std::is_sorted(ids.begin(), ids.end()) &&
                     std::adjacent_find(ids.begin(), ids.end()) == ids.end() && ids.back() == kDraftAdded0 + kDraftAdded - 1,
                 "hot vocabulary, script group 0 (%d ids): candidates in it %d/%d, ids ascending and distinct; drafts equal to "
                 "the full screen's %d/%zu (full drafts in the group %d)", int(ids.size()), cand_in, cand_n, same,
                 full.drafts.size(), full_in);
        run_wide_checks(G, fx, ck, "hot vocabulary");
        {   // lever 18b: the hot pick (chunk keys, skipped screen values), o and q|k|v at 4 chains per CTA and kp as
            // prod() per 32 rows against the forms before them (hot_select over all of z, one chain per CTA,
            // draft_prod_rows): whole rounds at 1..8 slots, n_live, on every script group, on group 0 alone, and there
            // with extras (ring 0: 300 ids outside it), every output bit for bit
            const int* rpos = fx.get("real_pos").as<int>();
            const int* ranc = fx.get("real_anchor").as<int>();
            std::vector<DraftSlot> sl(8);
            for (int j = 0; j < 8; ++j) sl[j] = {0, ranc[j % 4] + j / 4, rpos[j % 4] - 3 * (j / 4), 0};
            int* dex = nullptr;
            int* dexn = nullptr;
            CK(cudaMalloc(&dex, size_t(G.rings.count) * kDraftExtra * 4));
            CK(cudaMalloc(&dexn, size_t(G.rings.count) * 4));
            // first the full screen's candidates outside group 0 (they score high: the extras then win places among the
            // 32 best), then the lowest ids outside it
            std::vector<int> hx(size_t(G.rings.count) * kDraftExtra, 0), hxn(G.rings.count, 0);
            int k = 0;
            for (int c : full.cand)
                if (k < 300 && !std::binary_search(ids.begin(), ids.end(), c) && std::find(hx.begin(), hx.begin() + k, c) == hx.begin() + k)
                    hx[k++] = c;
            for (int id = 0; id < kHeadVocab && k < 300; ++id)
                if (!std::binary_search(ids.begin(), ids.end(), id) && std::find(hx.begin(), hx.begin() + k, id) == hx.begin() + k)
                    hx[k++] = id;
            hxn[0] = k;
            CK(cudaMemcpyAsync(dex, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice, G.st));
            CK(cudaMemcpyAsync(dexn, hxn.data(), hxn.size() * 4, cudaMemcpyHostToDevice, G.st));
            int same = 0, total = 0, xcand = 0;
            for (int v = 0; v < 3; ++v) {
                const bool ex = v == 2;
                set_groups(G, {v ? 1 : kAllGroups, 1, 1, 1});
                G.m.extra = ex ? dex : nullptr, G.m.extra_n = ex ? dexn : nullptr;
                for (int n : {1, 2, 3, 4, 5, 8})
                    for (int live : {-1, n - 1}) {
                        if (!live) continue;
                        const std::vector<DraftSlot> s(sl.begin(), sl.begin() + n);
                        g_draft_hot_pick = 0, g_draft_rows_cl = 0, g_draft_kp_split = 0;
                        const RoundResult a = run_round(G, s, n, live);
                        g_draft_hot_pick = -1, g_draft_rows_cl = -1, g_draft_kp_split = -1;
                        // poison the screen's values with a value above any score: a chunk the screen skipped and the
                        // pick read anyway would put its ids among the 32 best
                        CK(cudaMemsetAsync(draft_debug(G.scratch, G.m.scratch_slots).z, 0x7F,
                                           size_t(n) * kDraftDrafts * mh.screen.M * 4, G.st));
                        const RoundResult b = run_round(G, s, n, live);
                        const int m = live >= 0 ? live : n;
                        for (int j = 0; j < m; ++j) same += same_bits(a, j, b, j);
                        total += m;
                        if (ex)
                            for (int c : b.cand) xcand += !std::binary_search(ids.begin(), ids.end(), c);
                    }
            }
            G.m.extra = nullptr, G.m.extra_n = nullptr;
            ck.check(same == total, "hot pick, 4-chain and split products vs hot_select and the one-chain forms: %d of %d slots bit "
                     "for bit (1, 2, 3, 4, 5, 8 slots, n_live, all script groups, group 0, group 0 and 300 extras; %d candidates "
                     "from the extras)", same, total, xcand);
            CK(cudaFree(dex));
            CK(cudaFree(dexn));
        }
        run_groups(G, fx, ck);
        if (mode == "hot") {
            set_groups(G, {1, 1, 1, 1});
            std::printf("with the hot vocabulary (script group 0, %zu ids):\n", ids.size());
            run_speed(G);
            run_groups_speed(G);
        }
        G.m = keep;
        CK(cudaFree(hbuf));
    }
    std::printf("%s: %d checks, %d failed\n", ck.failed ? "FAIL" : "PASS", ck.run, ck.failed);
    return ck.failed ? 1 : 0;
}
