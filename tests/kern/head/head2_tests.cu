// head2_tests.cu - proves the stage-2 head (src/kern/head/head2.h) on the real lm_head: the in-place conversion equals
// the host reference byte for byte; head_screen: on 10,016 rows (the 34 real h of spec 07 plus rows derived from them
// and random rows) the screened top-K equals the full two-plane top-K (ids and values, bit for bit) for K = 1, 20, 32;
// logit error of the two-plane head against the BF16 head and against float64 logits; rows identical to the row alone;
// the fallback rows; a PDL graph; the drafter's high-plane top-16 and the exact rescoring of given ids; then speed per
// pass against the stage-1 head measured in the same run.
//   kern_head2_tests [all|check|speed] [rows]      rows: head_screen rows (default 10016)
//   kern_head2_tests approx [rows] [h.f32]         the approximate head (Head2::approx, README "Approximate head") for
//     C = 32, 64, 128: screened rows == full rows (masked) bit for bit, the masked full rows' finite logits == the exact
//     full pass, top-K against the exact head (rows: the h.f32 file's rows, f32 [n][2048], e.g. gate_run with
//     NIBBLER_DUMP_H, every n/rows-th; else make_rows), rows identical to the row alone, and speed against head2; the
//     engine's many-row head (head2_screen_rows, then head2 screened per 32 rows) with and without the screen's maxima
//     per 128 ids (lever 20h): bits and time.
//   kern_head2_tests mask                          masked rows (kHead2Masked, the forced tool call's name constraint),
//     exact head and approximate head C = 128 with exact_full (the engine's): top-K, argmax, lse and log-probabilities
//     of the listed ids against the exact full pass restricted to them (1 to 2048 ids, with and without the row's own
//     argmax), the same bits twice and for the row alone, every other row (screened and full) bit-identical to a call
//     without masks; then the cost of a masked row against none.
//   kern_head2_tests bits                          bitmask rows (kHead2Bits, kHead2BitsFull: structured output's masks,
//     src/grammar), exact head and approximate head C = 128 with exact_full: every id given is allowed with the full
//     pass's z, top-K against the exact full pass restricted to the mask, lse and log-probabilities of the full-pass rows
//     over the allowed ids, the fallback (more candidates than kHead2MaxCand), an all-ones mask == no mask, the same bits
//     twice and for the row alone, every other row bit-identical to a call without bits; then the cost of a bitmask row.
//   kern_head2_tests approx3 | mask3 | bits3       the same three with the 3-bit screen (README "Screen in 3 bits", the
//     engine's --head3) at C = 256; first: the screen the GPU built == the host reference for every id, and its values,
//     results, tau and candidate counts == those of the same matrix written out as NVFP4 at 1..32 rows (y, maxima at
//     33..128).
#include "src/kern/draft/draft.h"
#include "src/kern/head/head2.h"
#include <chrono>
#include <cstdarg>
#include "tests/kern/prod/kt.h"

using namespace fp4::kern;

namespace {

int g_fail = 0;
constexpr int V = kHeadVocab, H = kHeadHidden;
#ifdef _WIN32
const char* kRealH = "<ref>/scratch/07-output-head-verify/H64.npy";   // 34 x 2048 f64, spec 07
const char* kRealZ = "<ref>/scratch/07-output-head-verify/Z64.npy";   // 34 x 248320 f64 logits
#else
// Linux: the folder with the same two files is named by NIBBLER_SPEC07_DIR; not set, the test runs on random rows only.
const std::string kRealDir = std::getenv("NIBBLER_SPEC07_DIR") ? std::getenv("NIBBLER_SPEC07_DIR") : ".";
const std::string kRealHPath = kRealDir + "/H64.npy", kRealZPath = kRealDir + "/Z64.npy";
const char* kRealH = kRealHPath.c_str();
const char* kRealZ = kRealZPath.c_str();
#endif

void check(bool ok, const char* fmt, ...) {
    std::printf("CHECK %s ", ok ? "ok  " : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    std::fflush(stdout);
    if (!ok) g_fail = 1;
}

std::vector<double> read_npy_f64(const char* path, size_t count) {
    std::vector<double> v;
    FILE* f = std::fopen(path, "rb");
    if (!f) return v;
    unsigned char hdr[10];
    if (std::fread(hdr, 1, 10, f) == 10 && std::memcmp(hdr + 1, "NUMPY", 5) == 0) {
        const int hl = hdr[8] | (hdr[9] << 8);
        std::fseek(f, 10 + hl, SEEK_SET);
        v.resize(count);
        if (std::fread(v.data(), 8, count, f) != count) v.clear();
    }
    std::fclose(f);
    return v;
}

struct Dev {
    float* logits;
    int *argmax, *top_id, *full;
    float *max_logit, *lse, *top_logit, *top_lp;
    HeadOut out() const {
        HeadOut o;
        o.logits = logits, o.ldl = V, o.argmax = argmax, o.max_logit = max_logit, o.lse = lse, o.top_id = top_id,
        o.top_logit = top_logit, o.top_logprob = top_lp;
        return o;
    }
    Dev() {
        CK(cudaMalloc(&logits, size_t(32) * V * 4));
        CK(cudaMalloc(&argmax, 32 * 4));
        CK(cudaMalloc(&full, 32 * 4));
        CK(cudaMalloc(&top_id, 32 * kHeadMaxK * 4));
        CK(cudaMalloc(&max_logit, 32 * 4));
        CK(cudaMalloc(&lse, 32 * 4));
        CK(cudaMalloc(&top_logit, 32 * kHeadMaxK * 4));
        CK(cudaMalloc(&top_lp, 32 * kHeadMaxK * 4));
    }
    ~Dev() {
        for (void* p : {(void*)logits, (void*)argmax, (void*)full, (void*)top_id, (void*)max_logit, (void*)lse, (void*)top_logit,
                        (void*)top_lp})
            cudaFree(p);
    }
};

struct Res {
    int n = 0, k = 0;
    std::vector<float> logits, max_logit, lse, top_logit, top_lp;
    std::vector<int> argmax, top_id, full;
};
Res fetch(const Dev& d, int n, int k, bool logits = false) {
    Res r;
    r.n = n, r.k = k;
    if (logits) r.logits = kt::dev_download(d.logits, size_t(n) * V);
    r.argmax = kt::dev_download(d.argmax, n);
    r.full = kt::dev_download(d.full, n);
    r.max_logit = kt::dev_download(d.max_logit, n);
    r.lse = kt::dev_download(d.lse, n);
    r.top_id = kt::dev_download(d.top_id, size_t(n) * k);
    r.top_logit = kt::dev_download(d.top_logit, size_t(n) * k);
    r.top_lp = kt::dev_download(d.top_lp, size_t(n) * k);
    return r;
}
// argmax, max_logit, top ids and values equal (bits)
bool same_top(const Res& a, int ia, const Res& b, int ib) {
    const int k = a.k;
    return a.argmax[ia] == b.argmax[ib] && std::memcmp(&a.max_logit[ia], &b.max_logit[ib], 4) == 0 &&
           std::memcmp(&a.top_id[size_t(ia) * k], &b.top_id[size_t(ib) * k], k * 4) == 0 &&
           std::memcmp(&a.top_logit[size_t(ia) * k], &b.top_logit[size_t(ib) * k], k * 4) == 0;
}

// The h rows: 34 real rows of spec 07 (f64 -> f32), then derived and random rows (norms 67-155 as measured).
std::vector<float> make_rows(int n, const std::vector<double>& real) {
    std::vector<float> h(size_t(n) * H);
    const int nr = real.empty() ? 0 : 34;
    kt::Rng r{20261208};
    auto norm_to = [&](float* x, double target) {
        double s = 0;
        for (int i = 0; i < H; ++i) s += double(x[i]) * x[i];
        const double f = target / std::sqrt(s);
        for (int i = 0; i < H; ++i) x[i] = float(x[i] * f);
    };
    for (int j = 0; j < n; ++j) {
        float* x = &h[size_t(j) * H];
        if (j < nr) {
            for (int i = 0; i < H; ++i) x[i] = float(real[size_t(j) * H + i]);
            continue;
        }
        const int type = nr ? j % 4 : 3;
        const double* a = nr ? &real[size_t(r.below(nr)) * H] : nullptr;
        const double* b = nr ? &real[size_t(r.below(nr)) * H] : nullptr;
        double na = 0;
        if (a)
            for (int i = 0; i < H; ++i) na += a[i] * a[i];
        const double sa = std::sqrt(na / H);
        if (type == 0) {   // mix of two real rows plus 5% noise
            const double w = r.uni();
            for (int i = 0; i < H; ++i) x[i] = float(w * a[i] + (1 - w) * b[i] + 0.05 * sa * r.gauss());
        } else if (type == 1) {   // a real row with 20% noise
            for (int i = 0; i < H; ++i) x[i] = float(a[i] + 0.2 * sa * r.gauss());
        } else if (type == 2) {   // a real row, 2% noise
            for (int i = 0; i < H; ++i) x[i] = float(a[i] + 0.02 * sa * r.gauss());
        } else {   // random
            for (int i = 0; i < H; ++i) x[i] = float(r.gauss());
        }
        norm_to(x, 67.0 + 88.0 * r.uni());
    }
    return h;
}

// Logits of the BF16 head (stage 1, kern::head) for rows of h.
std::vector<float> stage1_logits(const uint16_t* dW, const std::vector<float>& h, int rows) {
    Dev d;
    void* scr;
    CK(cudaMalloc(&scr, head_scratch_bytes()));
    std::vector<float> z(size_t(rows) * V);
    float* dh = kt::dev_upload(h);
    for (int j0 = 0; j0 < rows; j0 += 32) {
        const int n = std::min(32, rows - j0);
        CK(head(dW, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, 1, d.out(), scr, nullptr, false));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&z[size_t(j0) * V], d.logits, size_t(n) * V * 4, cudaMemcpyDeviceToHost));
    }
    CK(cudaFree(dh));
    CK(cudaFree(scr));
    return z;
}

void speed_stage1(const uint16_t* dW, const std::vector<float>& h, std::vector<double>& us1) {
    Dev d;
    void* scr;
    CK(cudaMalloc(&scr, head_scratch_bytes()));
    float* dh = kt::dev_upload(std::vector<float>(h.begin(), h.begin() + 32 * H));
    const int C = 6;
    for (int n : {1, 2, 4, 8, 16, 32}) {
        const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < C; ++c) CK(head(dW, XFmt::f32, dh, H, n, nullptr, 20, d.out(), scr, s, true));
        }, 5);
        us1.push_back(1000.0 * t.best_ms / C);
        std::printf("SPEED stage-1 head (BF16) N=%-2d k=20: %7.1f us/pass (median %7.1f)\n", n, us1.back(), 1000.0 * t.median_ms / C);
    }
    CK(cudaFree(dh));
    CK(cudaFree(scr));
}

// The 3-bit screen (head2_screen3_build) against a host reference that rounds every id on its own and writes the matrix
// out as NVFP4: every code and scale. *wide: the reference on the device, an NVFP4 matrix with the same values.
void check_screen3(const std::vector<uint16_t>& W, const uint8_t* dev, const ProdMatrix& got, ProdMatrix* wide) {
    std::vector<float> e4(0x7F);
    for (int b = 0; b < 0x7F; ++b) e4[b] = float(kt::e4m3(b));
    auto to_e4m3 = [&](float t) {   // nearest, the even byte on a tie, at most 0x7E
        const int hi = int(std::lower_bound(e4.begin(), e4.end(), t) - e4.begin());
        if (hi == 0 || hi == 0x7F) return hi ? 0x7E : 0;
        const double up = double(e4[hi]) - t, down = double(t) - e4[hi - 1];
        return up < down || (up == down && !(hi & 1)) ? hi : hi - 1;
    };
    float amax = 0.f;
    for (uint16_t b : W) amax = std::fmax(amax, std::fabs(kt::bf16_to_f(b)));
    const float s2 = amax / (6.f * 448.f);
    std::vector<uint8_t> codes(size_t(V) * H / 2, 0), scales(size_t(V) * H / 16);
    kt::parallel_for(V, [&](int v) {
        static const float mags[4] = {.5f, 1.5f, 3.f, 6.f};
        for (int g = 0; g < H / 32; ++g) {
            float x[32], top = 0.f, least = INFINITY;
            for (int i = 0; i < 32; ++i) x[i] = kt::bf16_to_f(W[size_t(v) * H + g * 32 + i]), top = std::fmax(top, std::fabs(x[i]));
            auto level = [](float a, float s) { return a >= 4.5f * s ? 3 : a >= 2.25f * s ? 2 : a >= s ? 1 : 0; };
            const float t = top / (6.f * s2);
            int best = 0;
            for (int b = std::max(to_e4m3(0.3f * t), 1); b <= std::max(to_e4m3(t), 1); ++b) {
                const float s = e4[b] * s2;
                float err = 0.f;
                for (int i = 0; i < 32; ++i) {
                    const float q = mags[level(std::fabs(x[i]), s)] * s, d = std::fabs(x[i]) - q;
                    err = std::fma(d, d, err);
                }
                if (err < least) least = err, best = b;
            }
            scales[size_t(v) * (H / 16) + 2 * g] = scales[size_t(v) * (H / 16) + 2 * g + 1] = uint8_t(best);
            for (int i = 0; i < 32; ++i) {
                const int c = 2 * level(std::fabs(x[i]), e4[best] * s2) + 1 + (x[i] < 0.f ? 8 : 0), at = g * 32 + i;
                codes[size_t(v) * (H / 2) + at / 2] |= uint8_t(c << (4 * (at & 1)));
            }
        }
    });
    std::vector<uint8_t> cf(codes.size()), sf(scales.size());
    prod_nvfp4_layout(codes.data(), scales.data(), V, H, cf.data(), sf.data());
    const std::vector<uint8_t> h = kt::dev_download(dev, kScreen3Bytes);
    const uint32_t *w3 = reinterpret_cast<const uint32_t*>(h.data()), *s3 = reinterpret_cast<const uint32_t*>(h.data() + kScreen3CodeBytes);
    const uint32_t *w4 = reinterpret_cast<const uint32_t*>(cf.data()), *s4 = reinterpret_cast<const uint32_t*>(sf.data());
    long long bad = 0;
    for (size_t q = 0; q < size_t(V / 16) * (H / 256); ++q) {   // 4 K steps of a tile: 4 code words of 128 x 4 bytes, 16 scale words of 16
        for (int i = 0; i < 128; ++i) {
            constexpr uint32_t L = 0x11111111u;
            uint32_t last = L;
            for (int j = 0; j < 3; ++j) {
                const uint32_t u = w3[(q * 3 + j) * 128 + i];
                bad += (u | L) != w4[(q * 4 + j) * 128 + i];
                last |= (u & L) << (j + 1);
            }
            bad += last != w4[(q * 4 + 3) * 128 + i];
        }
        for (int i = 0; i < 64; ++i) bad += s3[q * 32 + i / 8 * 4 + i % 4] != s4[q * 64 + i];
    }
    check(bad == 0 && got.fmt == WFmt::nvfp4 && got.code_bits == 3 && got.scale2 == s2 && got.w == dev && got.s == dev + kScreen3CodeBytes,
          "3-bit screen (%.1f MB): the GPU's codes and scales of all %d ids == the host reference (%lld words differ)",
          kScreen3Bytes / 1e6, V, bad);
    *wide = ProdMatrix{WFmt::nvfp4, V, H, 1, kt::dev_upload(cf), kt::dev_upload(sf), s2};
}

double kl_softmax(const float* p_logits, const float* q_logits) {   // KL(p || q) over the full vocabulary
    double mp = -1e30, mq = -1e30;
    for (int v = 0; v < V; ++v) mp = std::max(mp, double(p_logits[v])), mq = std::max(mq, double(q_logits[v]));
    double sp = 0, sq = 0;
    for (int v = 0; v < V; ++v) sp += std::exp(p_logits[v] - mp), sq += std::exp(q_logits[v] - mq);
    const double lp = mp + std::log(sp), lq = mq + std::log(sq);
    double kl = 0;
    for (int v = 0; v < V; ++v) {
        const double a = p_logits[v] - lp, b = q_logits[v] - lq;
        kl += std::exp(a) * (a - b);
    }
    return kl;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    const bool s3 = mode == "approx3" || mode == "mask3" || mode == "bits3";   // with the 3-bit screen
    if (s3) mode.pop_back();
    const int kC = s3 ? kHead2Approx3 : 128;   // the engine's candidates per row
    const int nscreen = argc > 2 ? std::atoi(argv[2]) : 10016;
    const bool do_check = mode == "all" || mode == "check", do_speed = mode == "all" || mode == "speed";
    std::vector<uint16_t> W;
    {
        const kt::Ckpt ck(FP4_REPO_DIR);
        const kt::Tensor& t = ck.find("lm_head.weight");
        W.resize(t.bytes / 2);
        ck.read_into(t, W.data());
    }
    uint16_t* dW = kt::dev_upload(W);
    const std::vector<double> real = read_npy_f64(kRealH, size_t(34) * H);
    std::printf("INFO real h rows of spec 07: %s\n", real.empty() ? "not found (random rows only)" : "34 loaded");
    const std::vector<float> hs = make_rows(std::max(nscreen, 128), real);

    // ---- before the conversion: stage-1 speed and reference logits of 64 rows ----
    std::vector<double> us1;
    if (do_speed) speed_stage1(dW, hs, us1);
    const int kRef = 64;
    std::vector<float> z1;
    if (do_check) z1 = stage1_logits(dW, hs, kRef);

    // ---- the approximate head's screen, from the BF16 head (before the conversion) ----
    ProdMatrix screen{}, wide{};
    void* screen_buf = nullptr;
    if (s3) {
        CK(cudaMalloc(&screen_buf, kScreen3Bytes));
        const auto t0 = std::chrono::steady_clock::now();
        CK(head2_screen3_build(dW, screen_buf, nullptr, &screen));
        CK(cudaDeviceSynchronize());
        std::printf("INFO 3-bit screen built in %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        check_screen3(W, static_cast<const uint8_t*>(screen_buf), screen, &wide);
    } else if (mode == "approx" || mode == "mask" || mode == "bits") {
        CK(cudaMalloc(&screen_buf, draft_screen_bytes(0)));
        DraftModel tmp{};
        tmp.w.lm_head = dW;
        CK(draft_screen_build(tmp, screen_buf, nullptr, 0));
        screen = tmp.screen;
    }

    // ---- conversion in place ----
    float2* table;
    CK(cudaMalloc(&table, head2_table_bytes()));
    CK(head2_convert(dW, table, nullptr));
    CK(cudaDeviceSynchronize());
    const Head2 m{dW, table};
    void* scr;
    CK(cudaMalloc(&scr, head2_scratch_bytes()));
    std::printf("INFO head2 scratch %zu B, table %zu B\n", head2_scratch_bytes(), head2_table_bytes());

    if (do_check) {
        // A. conversion against the host reference, every row; weight error against BF16
        {
            const std::vector<uint8_t> planes = kt::dev_download(reinterpret_cast<const uint8_t*>(dW), size_t(V) * H * 2);
            const std::vector<float2> tab = kt::dev_download(table, V);
            std::atomic<long long> bad{0};
            std::vector<double> er(V), erel(V);
            kt::parallel_for(V / 16, [&](int T) {
                for (int r = 0; r < 16; ++r) {
                    const int v = T * 16 + r;
                    uint8_t hi[H], lo[H];
                    float2 sv;
                    head2_convert_row_host(&W[size_t(v) * H], hi, lo, &sv);
                    const uint8_t* ph = &planes[size_t(T) * kHead2TileBytes + r * 2048];
                    if (std::memcmp(hi, ph, H) || std::memcmp(lo, ph + 32768, H) || std::memcmp(&sv, &tab[v], 8)) ++bad;
                    double e = 0, n = 0;
                    for (int i = 0; i < H; ++i) {
                        const double w = kt::bf16_to_f(W[size_t(v) * H + i]);
                        const double q = double(sv.x) * (256.0 * (hi[i] - 128) + (lo[i] - 128));
                        e += (q - w) * (q - w), n += w * w;
                    }
                    er[v] = std::sqrt(e), erel[v] = std::sqrt(e / n);
                }
            });
            std::sort(er.begin(), er.end());
            std::sort(erel.begin(), erel.end());
            check(bad == 0, "conversion in place equals the host reference (planes and {s, e2}) in every one of %d rows "
                  "(%lld differ); weight error per row ||q - w||_2: median %.3g, max %.3g (relative median %.2g, max %.2g)",
                  V, bad.load(), er[V / 2], er[V - 1], erel[V / 2], erel[V - 1]);
        }
        Dev d, f;
        // B. logit error: two-plane full logits vs the BF16 head (64 rows) and vs float64 logits (34 real rows)
        {
            float* dh = kt::dev_upload(std::vector<float>(hs.begin(), hs.begin() + size_t(kRef) * H));
            std::vector<float> z2(size_t(kRef) * V);
            for (int j0 = 0; j0 < kRef; j0 += 32) {
                CK(head2_full(m, XFmt::f32, dh + size_t(j0) * H, H, 32, nullptr, 20, f.out(), scr, nullptr, false));
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(&z2[size_t(j0) * V], f.logits, size_t(32) * V * 4, cudaMemcpyDeviceToHost));
            }
            double mx = 0, mxreal = 0, klmax = 0, klsum = 0;
            int top1 = 0, top20 = 0;
            for (int j = 0; j < kRef; ++j) {
                const float* a = &z1[size_t(j) * V];
                const float* b = &z2[size_t(j) * V];
                for (int v = 0; v < V; ++v) {
                    mx = std::max(mx, double(std::fabs(a[v] - b[v])));
                    if (j < 34) mxreal = std::max(mxreal, double(std::fabs(a[v] - b[v])));
                }
                std::vector<int> ia(V), ib(V);
                for (int v = 0; v < V; ++v) ia[v] = ib[v] = v;
                auto ca = [&](int x, int y) { return a[x] > a[y] || (a[x] == a[y] && x < y); };
                auto cb = [&](int x, int y) { return b[x] > b[y] || (b[x] == b[y] && x < y); };
                std::partial_sort(ia.begin(), ia.begin() + 20, ia.end(), ca);
                std::partial_sort(ib.begin(), ib.begin() + 20, ib.end(), cb);
                top1 += ia[0] == ib[0];
                top20 += std::equal(ia.begin(), ia.begin() + 20, ib.begin());
                const double kl = kl_softmax(a, b);
                klmax = std::max(klmax, kl), klsum += kl;
            }
            std::printf("INFO two-plane vs BF16 head (h f16 vs bf16 at the product input), %d rows: max |dz| %.4g (34 real "
                        "rows %.4g), same argmax %d/%d, same ordered top-20 %d/%d, KL mean %.2e max %.2e nats\n",
                        kRef, mx, mxreal, top1, kRef, top20, kRef, klsum / kRef, klmax);
            check(top1 >= kRef - 1 && klmax < 1e-3, "two-plane head close to the BF16 head (argmax %d/%d, KL max %.2e)", top1,
                  kRef, klmax);
            const std::vector<double> z64 = real.empty() ? std::vector<double>() : read_npy_f64(kRealZ, size_t(34) * V);
            if (!z64.empty()) {
                double e1 = 0, e2 = 0;
                int t1 = 0, t2 = 0;
                for (int j = 0; j < 34; ++j) {
                    int a64 = 0;
                    for (int v = 0; v < V; ++v) {
                        const double r = z64[size_t(j) * V + v];
                        e1 = std::max(e1, std::fabs(z1[size_t(j) * V + v] - r));
                        e2 = std::max(e2, std::fabs(z2[size_t(j) * V + v] - r));
                        if (r > z64[size_t(j) * V + a64]) a64 = v;
                    }
                    int b1 = 0, b2 = 0;
                    for (int v = 1; v < V; ++v) {
                        if (z1[size_t(j) * V + v] > z1[size_t(j) * V + b1]) b1 = v;
                        if (z2[size_t(j) * V + v] > z2[size_t(j) * V + b2]) b2 = v;
                    }
                    t1 += b1 == a64, t2 += b2 == a64;
                }
                std::printf("INFO against float64 logits of the 34 real rows (spec 07 Z64): BF16 head max |dz| %.4g, argmax "
                            "%d/34; two-plane head max |dz| %.4g, argmax %d/34\n", e1, t1, e2, t2);
                check(e2 < 0.03, "two-plane logits within 0.03 of float64 on the 34 real rows (spec 07 7.2 proves 0.023 + "
                      "f16 input rounding): %.4g", e2);
            }
            CK(cudaFree(dh));
        }
        // C. head_screen: screened top-K == full two-plane top-K, K = 1, 20, 32, on nscreen rows
        {
            float* dh = kt::dev_upload(hs);
            const int Ks[3] = {1, 20, 32};
            std::vector<int> counts[3];
            int bad = 0, rows = 0, fall = 0, ovf[3] = {0, 0, 0};
            for (int j0 = 0, b = 0; j0 < nscreen; j0 += 32, ++b) {
                const int n = std::min(32, nscreen - j0), K = Ks[b % 3];
                CK(head2(m, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res rs = fetch(d, n, K);
                const std::vector<int> cnt = kt::dev_download(head2_debug_counts(scr), n);
                CK(head2_full(m, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, K, f.out(), scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res rf = fetch(f, n, K);
                for (int j = 0; j < n; ++j, ++rows) {
                    if (rs.full[j]) ++fall, ++ovf[b % 3];
                    else counts[b % 3].push_back(cnt[j]);
                    if (!same_top(rs, j, rf, j)) {
                        if (bad < 4)
                            std::printf("  row %d K %d: argmax %d vs %d, top0 %d vs %d, candidates %d\n", j0 + j, K, rs.argmax[j],
                                        rf.argmax[j], rs.top_id[size_t(j) * K], rf.top_id[size_t(j) * K], cnt[j]);
                        ++bad;
                    }
                }
            }
            check(bad == 0, "head_screen: %d rows (34 real, the rest derived or random), K = 1, 20, 32: screened top-K == full "
                  "two-plane top-K, ids and values bit for bit (%d rows differ; %d rows took the full pass)", rows, bad, fall);
            for (int i = 0; i < 3; ++i) {
                auto& c = counts[i];
                std::sort(c.begin(), c.end());
                if (c.empty()) continue;
                std::printf("INFO rescored ids per row, K = %d: median %d, p90 %d, p99 %d, max %d (%zu rows; %d overflowed "
                            "%d and ran the full pass)\n", Ks[i], c[c.size() / 2], c[c.size() * 9 / 10], c[c.size() * 99 / 100],
                            c.back(), c.size(), ovf[i], kHead2MaxCand);
            }
            // the real rows alone
            std::vector<int> cr;
            for (int K : {1, 20}) {
                CK(head2(m, XFmt::f32, dh, H, 32, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                std::vector<int> c = kt::dev_download(head2_debug_counts(scr), 32);
                std::sort(c.begin(), c.end());
                std::printf("INFO real rows 0-31, K = %d: rescored median %d, max %d (spec 07 7.2 int16 high plane: K=1 3/15, "
                            "K=20 123/432)\n", K, c[16], c[31]);
            }
            CK(cudaFree(dh));
        }
        // C2. per-row K (k_row): row j gets the top min(k, max(1, k_row[j])) of the full pass, the remaining ranks id -1
        {
            float* dh = kt::dev_upload(std::vector<float>(hs.begin() + 34 * H, hs.begin() + 66 * H));
            const int K = 20;
            std::vector<int> kr(32);
            for (int j = 0; j < 32; ++j) kr[j] = (j * 7) % 26 - 3;   // -3 .. 22: below 1 and above k included
            int* dkr = kt::dev_upload(kr);
            CK(head2(m, XFmt::f32, dh, H, 32, nullptr, K, dkr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rs = fetch(d, 32, K);
            CK(head2_full(m, XFmt::f32, dh, H, 32, nullptr, K, f.out(), scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rf = fetch(f, 32, K);
            int bad = 0;
            for (int j = 0; j < 32; ++j) {
                const int kj = std::max(1, std::min(K, kr[j]));
                const size_t o = size_t(j) * K;
                bad += rs.argmax[j] != rf.argmax[j] || std::memcmp(&rs.top_id[o], &rf.top_id[o], kj * 4) != 0 ||
                       std::memcmp(&rs.top_logit[o], &rf.top_logit[o], kj * 4) != 0;
                if (!rs.full[j])
                    for (int r = kj; r < K; ++r) bad += rs.top_id[o + r] != -1;
            }
            check(bad == 0, "per-row K (k_row -3..22, k = 20): each row's top-K_j equals the full pass, ranks past K_j are -1 "
                  "(%d differ)", bad);
            CK(cudaFree(dh));
            CK(cudaFree(dkr));
        }
        // D. special rows: h = 0 (every logit 0: every id ties, the candidate set overflows -> full pass), constant rows,
        //    and rows flagged full_rows: equal to head2_full including lse and log-probabilities
        {
            std::vector<float> hx(hs.begin(), hs.begin() + 32 * H);
            std::fill(hx.begin() + 3 * H, hx.begin() + 4 * H, 0.f);
            std::fill(hx.begin() + 7 * H, hx.begin() + 8 * H, 1.f);
            float* dh = kt::dev_upload(hx);
            std::vector<int> fr(32, 0);
            fr[5] = fr[20] = fr[31] = 1;
            int* dfr = kt::dev_upload(fr);
            const int K = 20;
            CK(head2(m, XFmt::f32, dh, H, 32, nullptr, K, nullptr, dfr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rs = fetch(d, 32, K, true);
            CK(head2_full(m, XFmt::f32, dh, H, 32, nullptr, K, f.out(), scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rf = fetch(f, 32, K, true);
            int bad = 0, fullbad = 0;
            for (int j = 0; j < 32; ++j) {
                bad += !same_top(rs, j, rf, j);
                if (rs.full[j])
                    fullbad += std::memcmp(&rs.lse[j], &rf.lse[j], 4) != 0 ||
                               std::memcmp(&rs.top_lp[size_t(j) * K], &rf.top_lp[size_t(j) * K], K * 4) != 0 ||
                               std::memcmp(&rs.logits[size_t(j) * V], &rf.logits[size_t(j) * V], size_t(V) * 4) != 0;
            }
            const bool flags = rs.full[3] && rs.full[5] && rs.full[20] && rs.full[31];
            int nfull = 0;
            for (int j = 0; j < 32; ++j) nfull += rs.full[j];
            check(bad == 0 && fullbad == 0 && flags,
                  "fallback: zero row (all ids tie) overflows to the full pass, rows 5, 20, 31 flagged full: top-K equal to the "
                  "full pass (%d differ), full rows' logits, lse and log-probabilities bit-identical (%d differ); %d rows full",
                  bad, fullbad, nfull);
            CK(cudaFree(dh));
            CK(cudaFree(dfr));
        }
        // E. rows identical to the row alone: n = 1, 5, 32 permuted, f32 and bf16 inputs, n_live
        {
            const int K = 20;
            std::vector<float> h32(hs.begin() + 34 * H, hs.begin() + 66 * H);
            float* dh = kt::dev_upload(h32);
            std::vector<Res> one(32);
            for (int j = 0; j < 32; ++j) {
                CK(head2(m, XFmt::f32, dh + size_t(j) * H, H, 1, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                one[j] = fetch(d, 1, K);
            }
            std::vector<int> perm(32);
            for (int i = 0; i < 32; ++i) perm[i] = i;
            kt::Rng rg{5};
            for (int i = 31; i > 0; --i) std::swap(perm[i], perm[rg.below(i + 1)]);
            std::vector<float> hp(32 * H);
            for (int i = 0; i < 32; ++i) std::memcpy(&hp[size_t(i) * H], &h32[size_t(perm[i]) * H], H * 4);
            float* dp = kt::dev_upload(hp);
            int* nl = kt::dev_upload(std::vector<int>{13});
            int bad = 0, cases = 0;
            CK(head2(m, XFmt::f32, dh, H, 5, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            Res r = fetch(d, 5, K);
            for (int i = 0; i < 5; ++i, ++cases) bad += !same_top(r, i, one[i], 0);
            CK(head2(m, XFmt::f32, dp, H, 32, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            r = fetch(d, 32, K);
            for (int i = 0; i < 32; ++i, ++cases) bad += !same_top(r, i, one[perm[i]], 0);
            CK(head2(m, XFmt::f32, dp, H, 32, nl, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            r = fetch(d, 13, K);
            for (int i = 0; i < 13; ++i, ++cases) bad += !same_top(r, i, one[perm[i]], 0);
            // bf16 rows equal f32 rows holding the same (bf16) values
            std::vector<uint16_t> hb(32 * H);
            std::vector<float> hbf(32 * H);
            for (size_t i = 0; i < hb.size(); ++i) hb[i] = kt::f_to_bf16(h32[i]), hbf[i] = kt::bf16_to_f(hb[i]);
            uint16_t* db = kt::dev_upload(hb);
            float* dbf = kt::dev_upload(hbf);
            CK(head2(m, XFmt::x16, db, H, 32, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rb = fetch(d, 32, K);
            CK(head2(m, XFmt::f32, dbf, H, 32, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rbf = fetch(d, 32, K);
            for (int i = 0; i < 32; ++i, ++cases) bad += !same_top(rb, i, rbf, i);
            check(bad == 0, "rows identical to the row alone (n = 5, 32 permuted, n_live 13 of 32) and bf16 rows equal to "
                  "f32 rows of the same values: %d of %d rows differ", bad, cases);
            // F. a PDL graph of two calls sharing the scratch equals plain launches
            Dev d2;
            kt::run_graph_once([&](cudaStream_t s) {
                CK(head2(m, XFmt::f32, dh, H, 5, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, s, true));
                CK(head2(m, XFmt::f32, dp, H, 32, nullptr, K, nullptr, nullptr, d2.out(), d2.full, scr, s, true));
            });
            const Res ga = fetch(d, 5, K), gb = fetch(d2, 32, K);
            int gbad = 0;
            for (int i = 0; i < 5; ++i) gbad += !same_top(ga, i, one[i], 0);
            for (int i = 0; i < 32; ++i) gbad += !same_top(gb, i, one[perm[i]], 0);
            check(gbad == 0, "PDL graph of two head2 calls sharing the scratch equals plain launches (%d rows differ)", gbad);
            // G. rescoring of given ids equals the full logits; the drafter's high-plane top-16 against the exact top-16
            CK(head2_full(m, XFmt::f32, dh, H, 32, nullptr, 16, f.out(), scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rf = fetch(f, 32, 16, true);
            std::vector<int> ids(32 * 64);
            kt::Rng ri{11};
            for (int j = 0; j < 32; ++j)
                for (int i = 0; i < 64; ++i) ids[j * 64 + i] = i < 16 ? rf.top_id[j * 16 + i] : ri.below(V);
            int* di = kt::dev_upload(ids);
            float* dz;
            CK(cudaMalloc(&dz, 32 * 64 * 4));
            CK(head2_rescore_ids(m, XFmt::f32, dh, H, 32, nullptr, di, 64, dz, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const std::vector<float> zz = kt::dev_download(dz, 32 * 64);
            int rbad = 0;
            for (int j = 0; j < 32; ++j)
                for (int i = 0; i < 64; ++i) rbad += std::memcmp(&zz[j * 64 + i], &rf.logits[size_t(j) * V + ids[j * 64 + i]], 4) != 0;
            check(rbad == 0, "head2_rescore_ids: 32 rows x 64 ids equal the full pass's logits bit for bit (%d differ)", rbad);
            CK(head2_scores(m, XFmt::f32, dh, H, 32, nullptr, d.logits, V, scr, nullptr, true));
            CK(head_select(32, nullptr, 16, d.out(), static_cast<char*>(scr) + (head2_scratch_bytes() - head_scratch_bytes()),
                           nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rd = fetch(d, 32, 16);
            int inter = 0, first = 0;
            for (int j = 0; j < 32; ++j) {
                first += rd.top_id[j * 16] == rf.top_id[j * 16];
                for (int a = 0; a < 16; ++a)
                    for (int b = 0; b < 16; ++b) inter += rd.top_id[j * 16 + a] == rf.top_id[j * 16 + b];
            }
            std::printf("INFO drafter candidates from the high plane alone (head2_scores + head_select k = 16) vs the exact "
                        "top-16: %.1f%% of ids shared, same first id in %d/32 rows\n", 100.0 * inter / (32 * 16), first);
            CK(cudaFree(di));
            CK(cudaFree(dz));
            CK(cudaFree(dh));
            CK(cudaFree(dp));
            CK(cudaFree(nl));
            CK(cudaFree(db));
            CK(cudaFree(dbf));
        }
    }

    if (mode == "approx") {
        std::vector<float> ha = hs;
        int na = nscreen;
        if (argc > 3) {   // real rows from a file (gate_run NIBBLER_DUMP_H): every (total / nscreen)-th
            FILE* fh = std::fopen(argv[3], "rb");
            if (!fh) return std::printf("FAIL cannot open %s\n", argv[3]), 1;
            std::fseek(fh, 0, SEEK_END);
#ifdef _MSC_VER
            const long long total = _ftelli64(fh) / (4LL * H);
#else   // glibc: ftello and fseeko with their 64-bit off_t
            const long long total = ftello(fh) / (4LL * H);
#endif
            const long long stride = std::max(1LL, total / nscreen);
            na = int(std::min<long long>(nscreen, total));
            ha.assign(size_t(na) * H, 0.f);
            for (int i = 0; i < na; ++i) {
#ifdef _MSC_VER
                _fseeki64(fh, (long long)i * stride * H * 4, SEEK_SET);
#else
                fseeko(fh, (off_t)i * stride * H * 4, SEEK_SET);
#endif
                if (std::fread(&ha[size_t(i) * H], 4, H, fh) != size_t(H)) return std::printf("FAIL short read\n"), 1;
            }
            std::fclose(fh);
            std::printf("INFO %d real rows of %s (every %lld-th of %lld)\n", na, argv[3], stride, total);
        } else {
            std::printf("INFO %d rows of make_rows (34 real of spec 07, the rest derived or random)\n", na);
        }
        float* dh = kt::dev_upload(ha);
        Dev d, f, e;
        for (int C : s3 ? std::vector<int>{128, 256} : std::vector<int>{32, 64, 128}) {
            Head2 ma = m;
            ma.screen = screen, ma.approx = C;
            const int Ks[3] = {1, 20, 32};
            int bad = 0, maskbad = 0, rows = 0, fall = 0, diff[3] = {0, 0, 0}, argdiff = 0, nrow[3] = {0, 0, 0};
            std::vector<int> fin;
            for (int j0 = 0, b = 0; j0 < na; j0 += 32, ++b) {
                const int n = std::min(32, na - j0), K = Ks[b % 3];
                CK(head2(ma, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res rs = fetch(d, n, K);
                CK(head2_full(ma, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, K, f.out(), scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res rf = fetch(f, n, K, true);
                CK(head2_full(m, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, K, e.out(), scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res re = fetch(e, n, K, true);
                for (int j = 0; j < n; ++j, ++rows) {
                    fall += rs.full[j];
                    if (!same_top(rs, j, rf, j)) {
                        if (bad < 4)
                            std::printf("  C %d row %d K %d: argmax %d vs %d, top0 %d vs %d\n", C, j0 + j, K, rs.argmax[j], rf.argmax[j],
                                        rs.top_id[size_t(j) * K], rf.top_id[size_t(j) * K]);
                        ++bad;
                    }
                    int nf = 0;
                    for (int v = 0; v < V; ++v) {
                        const float a = rf.logits[size_t(j) * V + v];
                        if (a == -INFINITY) continue;
                        ++nf;
                        maskbad += std::memcmp(&a, &re.logits[size_t(j) * V + v], 4) != 0;
                    }
                    fin.push_back(nf);
                    ++nrow[b % 3];
                    argdiff += rf.argmax[j] != re.argmax[j];
                    diff[b % 3] += std::memcmp(&rf.top_id[size_t(j) * K], &re.top_id[size_t(j) * K], K * 4) != 0;
                }
            }
            std::sort(fin.begin(), fin.end());
            check(bad == 0 && maskbad == 0 && fin.front() >= C,
                  "approx C = %d, %d rows, K = 1, 20, 32: screened == full (masked) bit for bit (%d differ, %d took the full "
                  "pass); kept logits == the exact full pass (%d differ); kept ids per row min %d median %d max %d", C, rows, bad,
                  fall, maskbad, fin.front(), fin[fin.size() / 2], fin.back());
            std::printf("INFO approx C = %d against the exact head: argmax differs in %d of %d rows; top-K ids differ in %d of %d "
                        "(K = 1), %d of %d (K = 20), %d of %d (K = 32)\n", C, argdiff, rows, diff[0], nrow[0], diff[1], nrow[1],
                        diff[2], nrow[2]);
        }
        if (s3) {   // the 3-bit kernels == NVFP4's on the same matrix, at every launch shape of the screen product
            int* nl;
            CK(cudaMalloc(&nl, 4));
            int ybad = 0, rbad = 0, calls = 0;
            const std::pair<int, int> shapes[] = {{1, 1}, {5, 5}, {8, 6}, {8, 8}, {13, 13}, {16, 16}, {17, 17}, {24, 20}, {32, 32}};
            for (const auto& c : shapes) {
                const int n = c.first, L = c.second;
                CK(cudaMemcpy(nl, &L, 4, cudaMemcpyHostToDevice));
                std::vector<float> y[2], tau[2];
                std::vector<int> cnt[2];
                Res r[2];
                for (int q = 0; q < 2; ++q) {
                    Head2 ma = m;
                    ma.screen = q ? screen : wide, ma.approx = kC;
                    CK(head2(ma, XFmt::f32, dh, H, n, nl, 20, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                    CK(cudaDeviceSynchronize());
                    r[q] = fetch(d, L, 20, true);
                    tau[q] = kt::dev_download(head2_debug_tau(scr), L), cnt[q] = kt::dev_download(head2_debug_counts(scr), L);
                }
                ybad += std::memcmp(r[0].logits.data(), r[1].logits.data(), size_t(L) * V * 4) != 0;
                rbad += tau[0] != tau[1] || cnt[0] != cnt[1];
                for (int j = 0; j < L; ++j) rbad += !same_top(r[0], j, r[1], j);
                ++calls;
            }
            check(ybad == 0 && rbad == 0, "3-bit screen, 1..32 rows (%d calls): y == the NVFP4 kernels on the same matrix (%d calls "
                  "differ), results, tau and candidates too (%d differ)", calls, ybad, rbad);
            CK(cudaFree(nl));
        }
        {   // rows identical to the row alone (C = kC, K = 20): 32 rows at once, n_live 13 of 32, against n = 1
            Head2 ma = m;
            ma.screen = screen, ma.approx = kC;
            const int K = 20;
            int* nl;
            CK(cudaMalloc(&nl, 4));
            const int thirteen = 13;
            CK(cudaMemcpy(nl, &thirteen, 4, cudaMemcpyHostToDevice));
            // From 17 rows the screen is the staged product with the chunk maxima in its epilogue (lever 18), alone the
            // prod() loop and chunkmax_kernel: tau and the candidate count of every row are compared too (bits).
            CK(head2(ma, XFmt::f32, dh, H, 32, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res r32 = fetch(d, 32, K);
            const std::vector<float> tau32 = kt::dev_download(head2_debug_tau(scr), 32);
            const std::vector<int> cnt32 = kt::dev_download(head2_debug_counts(scr), 32);
            CK(head2(ma, XFmt::f32, dh, H, 32, nl, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res r13 = fetch(d, 13, K);
            const std::vector<float> tau13 = kt::dev_download(head2_debug_tau(scr), 13);
            int ibad = 0, tbad = 0;
            for (int j = 0; j < 32; ++j) {
                CK(head2(ma, XFmt::f32, dh + size_t(j) * H, H, 1, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res r1 = fetch(d, 1, K);
                const float tau1 = kt::dev_download(head2_debug_tau(scr), 1)[0];
                const int cnt1 = kt::dev_download(head2_debug_counts(scr), 1)[0];
                ibad += !same_top(r32, j, r1, 0);
                tbad += std::memcmp(&tau32[j], &tau1, 4) != 0 || cnt32[j] != cnt1;
                if (j < 13) ibad += !same_top(r13, j, r1, 0), tbad += std::memcmp(&tau13[j], &tau1, 4) != 0;
            }
            check(ibad == 0 && tbad == 0,
                  "approx C = %d: rows of n = 32 and n_live 13 of 32 equal the row alone (%d differ; tau and candidates "
                  "%d differ)", kC, ibad, tbad);
            CK(cudaFree(nl));
        }
        {   // The engine's many-row head (lever 20h): head2_screen_rows for all rows, then head2(screened) per 32-row
            // slice, without and with the screen's maxima per 128 ids (pmax): y bit for bit, pmax = the maxima of y, and
            // every slice's results, tau and candidate counts bit for bit; then both forms' time.
            Head2 ma = m;
            ma.screen = screen, ma.approx = kC;
            Head2 mb = ma;   // the call without pmax; the 3-bit screen has none: the same matrix as NVFP4
            if (s3) mb.screen = wide;
            const int K = 20, RM = kHead2PmaxRows;
            float *y0, *y1, *pm;
            uint16_t* x16;
            int* nl;
            CK(cudaMalloc(&y0, size_t(RM) * V * 4));
            CK(cudaMalloc(&y1, size_t(RM) * V * 4));
            CK(cudaMalloc(&pm, size_t(RM) * kHead2Pieces * 4));
            CK(cudaMalloc(&x16, size_t(RM) * H * 2));
            CK(cudaMalloc(&nl, 8 * 4));
            std::vector<float> hm(size_t(RM) * H);
            for (int j = 0; j < RM; ++j) std::memcpy(&hm[size_t(j) * H], &ha[size_t(j % na) * H], H * 4);
            float* dm = kt::dev_upload(hm);
            Dev d1;
            // the slices' live counts at nl[1 + g], the whole call's at nl[0]
            auto slices = [&](int R, float* y, const float* p, Dev& dv, cudaStream_t s) {
                for (int g = 0; g * 32 < R; ++g) {
                    HeadOut o = dv.out();
                    o.logits = y + size_t(g) * 32 * V;
                    CK(head2(ma, XFmt::f32, dm + size_t(g) * 32 * H, H, 32, nl + 1 + g, K, nullptr, nullptr, o, dv.full, scr, s,
                             true, true, nullptr, nullptr, p ? p + size_t(g) * 32 * kHead2Pieces : nullptr));
                }
            };
            int ybad = 0, pbad = 0, rbad = 0, cases = 0;
            const std::pair<int, int> checks[] = {{40, 40}, {64, 50}, {64, 64}, {112, 100}, {128, 128}};
            for (const auto& rl : checks) {
                const int R = rl.first, L = rl.second;
                std::vector<int> hl(8, 0);
                hl[0] = L;
                for (int g = 0; g < 4; ++g) hl[1 + g] = std::clamp(L - 32 * g, 0, 32);
                CK(cudaMemcpy(nl, hl.data(), 8 * 4, cudaMemcpyHostToDevice));
                CK(head2_screen_rows(mb, dm, H, R, nl, y0, V, x16, nullptr, true));
                CK(head2_screen_rows(ma, dm, H, R, nl, y1, V, x16, nullptr, true, pm));
                CK(cudaDeviceSynchronize());
                const std::vector<float> a = kt::dev_download(y0, size_t(L) * V), b = kt::dev_download(y1, size_t(L) * V);
                const std::vector<float> p = kt::dev_download(pm, size_t(L) * kHead2Pieces);
                ybad += std::memcmp(a.data(), b.data(), a.size() * 4) != 0;
                for (int j = 0; j < L; ++j)
                    for (int q = 0; q < kHead2Pieces; ++q) {
                        float mx = -INFINITY;
                        for (int i = 0; i < 128; ++i) mx = std::fmax(mx, a[size_t(j) * V + q * 128 + i]);
                        pbad += !(mx == p[size_t(j) * kHead2Pieces + q]);
                    }
                // slices: old form into d (y0), new into d1 (y1); compare per slice (the scratch is shared: fetch after each)
                for (int g = 0; g * 32 < R; ++g) {
                    const int n = hl[1 + g];
                    HeadOut o = d.out(), o1 = d1.out();
                    o.logits = y0 + size_t(g) * 32 * V, o1.logits = y1 + size_t(g) * 32 * V;
                    CK(head2(ma, XFmt::f32, dm + size_t(g) * 32 * H, H, 32, nl + 1 + g, K, nullptr, nullptr, o, d.full, scr,
                             nullptr, true, true));
                    CK(cudaDeviceSynchronize());
                    const Res r0 = fetch(d, std::max(n, 1), K);
                    const std::vector<float> t0 = kt::dev_download(head2_debug_tau(scr), 32);
                    const std::vector<int> c0 = kt::dev_download(head2_debug_counts(scr), 32);
                    CK(head2(ma, XFmt::f32, dm + size_t(g) * 32 * H, H, 32, nl + 1 + g, K, nullptr, nullptr, o1, d1.full, scr,
                             nullptr, true, true, nullptr, nullptr, pm + size_t(g) * 32 * kHead2Pieces));
                    CK(cudaDeviceSynchronize());
                    const Res r1 = fetch(d1, std::max(n, 1), K);
                    const std::vector<float> t1 = kt::dev_download(head2_debug_tau(scr), 32);
                    const std::vector<int> c1 = kt::dev_download(head2_debug_counts(scr), 32);
                    for (int j = 0; j < n; ++j, ++cases)
                        rbad += !same_top(r0, j, r1, j) || r0.full[j] != r1.full[j] || std::memcmp(&t0[j], &t1[j], 4) != 0 ||
                                c0[j] != c1[j];
                }
            }
            check(ybad == 0 && pbad == 0 && rbad == 0,
                  "approx C = %d, many-row head (lever 20h): head2_screen_rows with pmax (40, 50 and 64 of 64, 100 of 112, 128 "
                  "rows) y == without (%d calls differ), pmax == y's maxima per 128 ids (%d differ); head2(screened) per slice "
                  "with pmax == without in %d of %d rows (results, full pass, tau, candidates)", kC, ybad, pbad, cases - rbad, cases);
            // speed: the screen alone, and screen + 4 slices (the engine's head at 128 rows), without / with pmax
            const std::pair<int, int> speeds[] = {{64, 64}, {128, 128}, {128, 100}};
            for (const auto& rl : speeds) {
                const int R = rl.first, L = rl.second;
                std::vector<int> hl(8, 0);
                hl[0] = L;
                for (int g = 0; g < 4; ++g) hl[1 + g] = std::clamp(L - 32 * g, 0, 32);
                CK(cudaMemcpy(nl, hl.data(), 8 * 4, cudaMemcpyHostToDevice));
                double us[2][2];
                for (int f2 = 0; f2 < 2; ++f2)
                    for (int w = 0; w < 2; ++w) {
                        const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                            for (int q = 0; q < 3; ++q) {
                                CK(head2_screen_rows(f2 ? ma : mb, dm, H, R, nl, f2 ? y1 : y0, V, x16, s, true, f2 ? pm : nullptr));
                                if (w) slices(R, f2 ? y1 : y0, f2 ? pm : nullptr, f2 ? d1 : d, s);
                            }
                        }, 7);
                        us[f2][w] = 1000.0 * t.median_ms / 3;
                    }
                std::printf("SPEED many-row head %d of %d rows (median of 7 graphs of 3): screen %7.1f -> %7.1f us, screen + "
                            "%d slices %7.1f -> %7.1f us (without -> with pmax)\n", L, R, us[0][0], us[1][0], (R + 31) / 32,
                            us[0][1], us[1][1]);
                std::fflush(stdout);
            }
            CK(cudaFree(y0));
            CK(cudaFree(y1));
            CK(cudaFree(pm));
            CK(cudaFree(x16));
            CK(cudaFree(nl));
            CK(cudaFree(dm));
        }
        {   // speed: head2 exact vs approx, N = 1..32, k = 20 and 1
            const int Cn = 6;
            for (int n : {1, 2, 4, 8, 16, 32}) {
                double us[2][2];
                for (int a = 0; a < 2; ++a) {
                    Head2 ma = m;
                    if (a) ma.screen = screen, ma.approx = kC;
                    int c = 0;
                    for (int K : {20, 1}) {
                        const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                            for (int q = 0; q < Cn; ++q)
                                CK(head2(ma, XFmt::f32, dh, H, n, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, s, true));
                        }, 5);
                        us[a][c++] = 1000.0 * t.best_ms / Cn;
                    }
                }
                std::printf("SPEED N=%-2d head2 exact k=20 %7.1f us, k=1 %7.1f | approx C=%d k=20 %7.1f, k=1 %7.1f | saved %6.1f / %6.1f\n",
                            n, us[0][0], us[0][1], kC, us[1][0], us[1][1], us[0][0] - us[1][0], us[0][1] - us[1][1]);
                std::fflush(stdout);
            }
        }
        CK(cudaFree(dh));
        CK(cudaFree(screen_buf));
    }
    if (mode == "mask") {
        float* dh = kt::dev_upload(std::vector<float>(hs.begin() + 34 * H, hs.begin() + 66 * H));
        Dev d, d2, b, f;
        CK(head2_full(m, XFmt::f32, dh, H, 32, nullptr, 20, f.out(), scr, nullptr, true));
        CK(cudaDeviceSynchronize());
        const Res rf = fetch(f, 32, 20, true);
        // rows 1, 5, ..., 29 masked: 1 to 2048 ascending distinct ids, every other list with the row's own argmax
        const int sizes[8] = {1, 7, 20, 50, 203, 600, 2048, 3};
        std::vector<int> masks(size_t(32) * kHead2MaskLd, 0), fr(32, 0), frb(32, 0);
        std::vector<std::vector<int>> lists(32);
        kt::Rng rg{1222};
        for (int q = 0; q < 8; ++q) {
            const int j = 4 * q + 1;
            std::vector<int>& L = lists[j];
            std::vector<char> in(V, 0);
            if (q % 2 == 0) in[rf.argmax[j]] = 1, L.push_back(rf.argmax[j]);
            while (int(L.size()) < sizes[q]) {
                const int v = rg.below(V);
                if (!in[v]) in[v] = 1, L.push_back(v);
            }
            std::sort(L.begin(), L.end());
            masks[size_t(j) * kHead2MaskLd] = int(L.size());
            std::copy(L.begin(), L.end(), masks.begin() + size_t(j) * kHead2MaskLd + 1);
            fr[j] = kHead2Masked;
        }
        fr[6] = fr[20] = frb[6] = frb[20] = 1;   // full rows (logprobs) beside the masked ones
        int* dmask = kt::dev_upload(masks);
        int* dfr = kt::dev_upload(fr);
        int* dfrb = kt::dev_upload(frb);
        // the row alone: row 17's list (203 ids) as row 0 of a call with n = 1
        std::vector<int> mask1(kHead2MaskLd, 0);
        std::copy(masks.begin() + size_t(17) * kHead2MaskLd, masks.begin() + size_t(18) * kHead2MaskLd, mask1.begin());
        int* dmask1 = kt::dev_upload(mask1);
        int* dfr1 = kt::dev_upload(std::vector<int>{kHead2Masked});
        const int K = 20;
        for (int a = 0; a < 2; ++a) {
            Head2 mh = m;
            if (a) mh.screen = screen, mh.approx = kC, mh.exact_full = true;
            CK(head2(mh, XFmt::f32, dh, H, 32, nullptr, K, nullptr, dfr, d.out(), d.full, scr, nullptr, true, false, dmask));
            CK(cudaDeviceSynchronize());
            const Res ra = fetch(d, 32, K, true);
            CK(head2(mh, XFmt::f32, dh, H, 32, nullptr, K, nullptr, dfr, d2.out(), d2.full, scr, nullptr, true, false, dmask));
            CK(cudaDeviceSynchronize());
            const Res ra2 = fetch(d2, 32, K);
            CK(head2(mh, XFmt::f32, dh, H, 32, nullptr, K, nullptr, dfrb, b.out(), b.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rb = fetch(b, 32, K, true);
            CK(head2(mh, XFmt::f32, dh + size_t(17) * H, H, 1, nullptr, K, nullptr, dfr1, d2.out(), d2.full, scr, nullptr, true,
                     false, dmask1));
            CK(cudaDeviceSynchronize());
            const Res r1 = fetch(d2, 1, K);
            int mbad = 0, lpbad = 0, again = 0, ubad = 0, with_arg = 0;
            double lerr = 0;
            for (int j = 0; j < 32; ++j) {
                const size_t o = size_t(j) * K;
                if (fr[j] != kHead2Masked) {   // every other row: the bits of the call without masks
                    ubad += !same_top(ra, j, rb, j) || ra.full[j] != rb.full[j] || std::memcmp(&ra.lse[j], &rb.lse[j], 4) != 0 ||
                            std::memcmp(&ra.top_lp[o], &rb.top_lp[o], K * 4) != 0;
                    if (fr[j] == 1) ubad += std::memcmp(&ra.logits[size_t(j) * V], &rb.logits[size_t(j) * V], size_t(V) * 4) != 0;
                    continue;
                }
                std::vector<int> L = lists[j];
                const float* z = &rf.logits[size_t(j) * V];
                std::sort(L.begin(), L.end(), [&](int x, int y) { return z[x] > z[y] || (z[x] == z[y] && x < y); });
                with_arg += L[0] == rf.argmax[j];
                const int kk = std::min(int(L.size()), K);
                for (int r = 0; r < K; ++r) {
                    const int id = r < kk ? L[r] : -1;
                    const float zw = r < kk ? z[id] : -INFINITY;
                    const float lw = r < kk ? ra.top_logit[o + r] - ra.lse[j] : -INFINITY;
                    mbad += ra.top_id[o + r] != id || std::memcmp(&ra.top_logit[o + r], &zw, 4) != 0;
                    lpbad += std::memcmp(&ra.top_lp[o + r], &lw, 4) != 0;
                }
                mbad += ra.argmax[j] != L[0] || std::memcmp(&ra.max_logit[j], &z[L[0]], 4) != 0 || ra.full[j] != 0;
                double mx = -1e30, sum = 0;
                for (int v : L) mx = std::max(mx, double(z[v]));
                for (int v : L) sum += std::exp(double(z[v]) - mx);
                lerr = std::max(lerr, std::fabs(double(ra.lse[j]) - (mx + std::log(sum))));
                again += !same_top(ra, j, ra2, j) || std::memcmp(&ra.lse[j], &ra2.lse[j], 4) != 0 ||
                         std::memcmp(&ra.top_lp[o], &ra2.top_lp[o], K * 4) != 0;
            }
            again += !same_top(ra, 17, r1, 0) || std::memcmp(&ra.lse[17], &r1.lse[0], 4) != 0 ||
                     std::memcmp(&ra.top_lp[size_t(17) * K], &r1.top_lp[0], K * 4) != 0;
            check(mbad == 0 && lpbad == 0 && lerr < 1e-4 && again == 0 && ubad == 0,
                  "%s head, 8 masked rows of 1-2048 ids (%d of them led by the row's own argmax), rows 6 and 20 full, k = 20: "
                  "masked top-K and argmax == the exact full pass restricted to the list, ranks past the list -1 / -inf (%d "
                  "differ), top_logprob == z - lse (%d differ), lse within %.2g of float64; same bits twice and alone (%d "
                  "differ); the 24 other rows bit-identical to a call without masks (%d differ)",
                  a ? (s3 ? "approximate (3-bit screen, C = 256, exact_full)" : "approximate (C = 128, exact_full)") : "exact", with_arg, mbad, lpbad, lerr, again, ubad);
        }
        {   // cost: the engine's head (C = 128, exact_full), one masked row of 203 / 2048 ids against none
            Head2 mh = m;
            mh.screen = screen, mh.approx = kC, mh.exact_full = true;
            std::vector<int> m0(size_t(32) * kHead2MaskLd, 0);
            int* dm0 = kt::dev_upload(m0);
            for (int n : {1, 4, 32}) {
                double us[3];
                for (int c = 0; c < 3; ++c) {
                    std::vector<int> f0(32, 0);
                    if (c) f0[0] = kHead2Masked;
                    std::vector<int> mm(size_t(kHead2MaskLd), 0);
                    const std::vector<int>& src = lists[c == 1 ? 17 : 25];   // 203 / 2048 ids
                    mm[0] = int(src.size());
                    std::copy(src.begin(), src.end(), mm.begin() + 1);
                    CK(cudaMemcpy(dm0, mm.data(), mm.size() * 4, cudaMemcpyHostToDevice));
                    int* df0 = kt::dev_upload(f0);
                    const int Cn = 6;
                    const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                        for (int q = 0; q < Cn; ++q)
                            CK(head2(mh, XFmt::f32, dh, H, n, nullptr, K, nullptr, df0, d.out(), d.full, scr, s, true, false, dm0));
                    }, 5);
                    us[c] = 1000.0 * t.best_ms / Cn;
                    CK(cudaFree(df0));
                }
                std::printf("SPEED mask N=%-2d head2 (C=128) no mask %7.1f us | row 0 masked, 203 ids %7.1f (%+6.1f) | 2048 ids "
                            "%7.1f (%+6.1f)\n", n, us[0], us[1], us[1] - us[0], us[2], us[2] - us[0]);
                std::fflush(stdout);
            }
            CK(cudaFree(dm0));
        }
        for (void* p : {(void*)dh, (void*)dmask, (void*)dfr, (void*)dfrb, (void*)dmask1, (void*)dfr1}) CK(cudaFree(p));
        CK(cudaFree(screen_buf));
    }
    if (mode == "bits") {
        float* dh = kt::dev_upload(std::vector<float>(hs.begin() + 34 * H, hs.begin() + 66 * H));
        Dev d, d2, b, f;
        CK(head2_full(m, XFmt::f32, dh, H, 32, nullptr, 20, f.out(), scr, nullptr, true));
        CK(cudaDeviceSynchronize());
        const Res rf = fetch(f, 32, 20, true);
        // Bitmask rows (kHead2Bits): random masks of 90 / 50 / 5 % of the ids, 2,100 random ids (just past a list), 3 ids
        // (fewer than K), 3,000 ids in 6 neighbouring chunks (more candidates than kHead2MaxCand: the full pass), every id
        // but the row's argmax, every id; kHead2BitsFull rows (logprobs) of 50 % and 5 %; rows 6 and 20 plain full rows.
        enum Kind { kNone, kRand, kCount, kCluster, kNoArg, kAll };
        struct Spec {
            int row, fr, kind;
            double p;
        };
        const Spec specs[10] = {{1, kHead2Bits, kRand, 0.9},     {5, kHead2Bits, kRand, 0.5},    {9, kHead2Bits, kRand, 0.05},
                                {13, kHead2Bits, kCount, 2100},  {17, kHead2Bits, kCount, 3},    {21, kHead2Bits, kCluster, 3000},
                                {25, kHead2Bits, kNoArg, 0},     {29, kHead2Bits, kAll, 0},      {3, kHead2BitsFull, kRand, 0.5},
                                {11, kHead2BitsFull, kRand, 0.05}};
        std::vector<uint32_t> bits(size_t(32) * kHead2BitsLd, 0u);
        std::vector<int> fr(32, 0), frb(32, 0), kind(32, kNone);
        kt::Rng rg{1223};
        for (const Spec& sp : specs) {
            uint32_t* w = &bits[size_t(sp.row) * kHead2BitsLd];
            auto set = [&](int v) { w[v >> 5] |= 1u << (v & 31); };
            if (sp.kind == kRand)
                for (int v = 0; v < V; ++v) {
                    if (rg.uni() < sp.p) set(v);
                }
            else if (sp.kind == kCount)
                for (int c = 0; c < int(sp.p);) {
                    const int v = rg.below(V);
                    if (!((w[v >> 5] >> (v & 31)) & 1u)) set(v), ++c;
                }
            else if (sp.kind == kCluster)
                for (int v = 100 * 512; v < 100 * 512 + int(sp.p); ++v) set(v);
            else
                for (int v = 0; v < V; ++v)
                    if (sp.kind == kAll || v != rf.argmax[sp.row]) set(v);
            fr[sp.row] = sp.fr, kind[sp.row] = sp.kind;
        }
        fr[6] = fr[20] = frb[6] = frb[20] = 1;
        auto ok_id = [&](int j, int v) { return (bits[size_t(j) * kHead2BitsLd + (v >> 5)] >> (v & 31)) & 1u; };
        uint32_t* dbits = kt::dev_upload(bits);
        int* dfr = kt::dev_upload(fr);
        int* dfrb = kt::dev_upload(frb);
        // the row alone: row 9's mask as row 0 of a call with n = 1
        uint32_t* dbits1 = kt::dev_upload(std::vector<uint32_t>(bits.begin() + size_t(9) * kHead2BitsLd,
                                                                bits.begin() + size_t(10) * kHead2BitsLd));
        int* dfr1 = kt::dev_upload(std::vector<int>{kHead2Bits});
        const int K = 20;
        // the reference of a bitmask row: the exact full pass restricted to its ids, by (z desc, id asc)
        std::vector<std::vector<int>> ref(32);
        std::vector<double> ref_lse(32, 0.0);
        for (int j = 0; j < 32; ++j) {
            if (kind[j] == kNone) continue;
            const float* z = &rf.logits[size_t(j) * V];
            std::vector<int> L;
            for (int v = 0; v < V; ++v)
                if (ok_id(j, v)) L.push_back(v);
            const int kk = std::min(int(L.size()), K);
            std::partial_sort(L.begin(), L.begin() + kk, L.end(), [&](int x, int y) { return z[x] > z[y] || (z[x] == z[y] && x < y); });
            double mx = -1e30, sum = 0;
            for (int v : L) mx = std::max(mx, double(z[v]));
            for (int v : L) sum += std::exp(double(z[v]) - mx);
            ref_lse[j] = mx + std::log(sum);
            L.resize(kk);
            ref[j] = L;
        }
        for (int a = 0; a < 2; ++a) {
            Head2 mh = m;
            if (a) mh.screen = screen, mh.approx = kC, mh.exact_full = true;
            CK(head2(mh, XFmt::f32, dh, H, 32, nullptr, K, nullptr, dfr, d.out(), d.full, scr, nullptr, true, false, nullptr, dbits));
            CK(cudaDeviceSynchronize());
            const Res ra = fetch(d, 32, K, true);
            CK(head2(mh, XFmt::f32, dh, H, 32, nullptr, K, nullptr, dfr, d2.out(), d2.full, scr, nullptr, true, false, nullptr, dbits));
            CK(cudaDeviceSynchronize());
            const Res ra2 = fetch(d2, 32, K);
            CK(head2(mh, XFmt::f32, dh, H, 32, nullptr, K, nullptr, dfrb, b.out(), b.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rb = fetch(b, 32, K, true);
            CK(head2(mh, XFmt::f32, dh + size_t(9) * H, H, 1, nullptr, K, nullptr, dfr1, d2.out(), d2.full, scr, nullptr, true, false,
                     nullptr, dbits1));
            CK(cudaDeviceSynchronize());
            const Res r1 = fetch(d2, 1, K);
            int tbad = 0, idbad = 0, zbad = 0, lpbad = 0, lgbad = 0, again = 0, ubad = 0, allbad = 0, fullbad = 0, agree = 0, nscr = 0;
            double lerr = 0;
            for (int j = 0; j < 32; ++j) {
                const size_t o = size_t(j) * K;
                if (kind[j] == kNone) {   // every other row: the bits of the call without bits
                    ubad += !same_top(ra, j, rb, j) || ra.full[j] != rb.full[j] || std::memcmp(&ra.lse[j], &rb.lse[j], 4) != 0 ||
                            std::memcmp(&ra.top_lp[o], &rb.top_lp[o], K * 4) != 0;
                    if (fr[j] == 1) ubad += std::memcmp(&ra.logits[size_t(j) * V], &rb.logits[size_t(j) * V], size_t(V) * 4) != 0;
                    continue;
                }
                const float* z = &rf.logits[size_t(j) * V];
                const std::vector<int>& L = ref[j];
                const int kk = int(L.size());
                const bool ran_full = ra.full[j] != 0;
                // every id given is allowed and carries the exact full pass's z
                for (int r = 0; r < K; ++r) {
                    const int id = ra.top_id[o + r];
                    if (r >= kk) {
                        idbad += id != -1 || ra.top_logit[o + r] != -INFINITY;
                        continue;
                    }
                    idbad += id < 0 || id >= V || !ok_id(j, id);
                    if (id >= 0 && id < V) zbad += std::memcmp(&ra.top_logit[o + r], &z[id], 4) != 0;
                }
                // the exact head (and every row that ran the full pass): top-K == the reference
                bool same = ra.argmax[j] == L[0];
                for (int r = 0; r < kk; ++r) same = same && ra.top_id[o + r] == L[r];
                agree += same;
                if (!a || ran_full || fr[j] == kHead2BitsFull) tbad += !same;
                if (ran_full) {   // lse over the allowed ids, log-probabilities z - lse, every other id at -inf
                    lerr = std::max(lerr, std::fabs(double(ra.lse[j]) - ref_lse[j]));
                    for (int r = 0; r < kk; ++r) {
                        const float lw = ra.top_logit[o + r] - ra.lse[j];
                        lpbad += std::memcmp(&ra.top_lp[o + r], &lw, 4) != 0;
                    }
                    const float* zl = &ra.logits[size_t(j) * V];
                    for (int v = 0; v < V; ++v)
                        lgbad += ok_id(j, v) ? std::memcmp(&zl[v], &z[v], 4) != 0 : zl[v] != -INFINITY;
                } else {
                    ++nscr;
                    lpbad += !std::isnan(ra.lse[j]);
                }
                // which rows run the full pass: the BitsFull rows and the 3,000 neighbouring ids, no other
                fullbad += ran_full != (fr[j] == kHead2BitsFull || kind[j] == kCluster);
                if (kind[j] == kAll)   // every id allowed: the bits of the row without a mask
                    allbad += !same_top(ra, j, rb, j) || ra.full[j] != rb.full[j];
                again += !same_top(ra, j, ra2, j) || std::memcmp(&ra.lse[j], &ra2.lse[j], 4) != 0 ||
                         std::memcmp(&ra.top_lp[o], &ra2.top_lp[o], K * 4) != 0;
            }
            again += !same_top(ra, 9, r1, 0) || ra.full[9] != r1.full[0];
            check(idbad == 0 && zbad == 0 && tbad == 0 && lpbad == 0 && lgbad == 0 && lerr < 1e-4 && again == 0 && ubad == 0 &&
                      allbad == 0 && fullbad == 0,
                  "%s head, 10 bitmask rows (90/50/5 %%, 2,100, 3, 3,000 clustered, all but the argmax, all; 2 of them "
                  "kHead2BitsFull), rows 6 and 20 full, k = 20: every id allowed (%d bad) with the full pass's z (%d differ); "
                  "top-K == the exact full pass restricted to the mask in %d of 10 rows (%s, %d differ); full-pass rows: "
                  "lse within %.2g of float64, top_logprob == z - lse, other ids -inf (%d / %d differ), screened rows lse NaN; "
                  "the full pass where expected (%d wrong); all-ones mask == no mask (%d differ); same bits twice and alone "
                  "(%d differ); the 20 other rows bit-identical to a call without bits (%d differ)",
                  a ? (s3 ? "approximate (3-bit screen, C = 256, exact_full)" : "approximate (C = 128, exact_full)") : "exact", idbad, zbad, agree,
                  a ? "required for the full-pass rows; screened: the C best screened allowed ids" : "required for every row",
                  tbad, lerr, lpbad, lgbad, fullbad, allbad, again, ubad);
            std::printf("INFO %s head: %d bitmask rows screened within the mask\n", a ? "approximate" : "exact", nscr);
        }
        {   // cost: the engine's head (C = 128, exact_full), one bitmask row against none; the words from mapped memory
            Head2 mh = m;
            mh.screen = screen, mh.approx = kC, mh.exact_full = true;
            uint32_t *hb = nullptr, *db = nullptr;
            CK(cudaHostAlloc(&hb, size_t(32) * kHead2BitsLd * 4, cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&db), hb, 0));
            const int rows_of[6] = {0, 5, 9, 17, 5, 0};   // c: none, 50 %, 5 %, 3 ids, 50 % (the full pass), none
            for (int n : {1, 4, 32}) {
                double us[6];
                for (int c = 0; c < 6; ++c) {   // c = 5: a plain full row (logprobs without a mask), the base of c = 4
                    std::vector<int> f0(32, 0);
                    if (c) f0[0] = c == 5 ? 1 : c == 4 ? kHead2BitsFull : kHead2Bits;
                    std::memcpy(hb, &bits[size_t(rows_of[c]) * kHead2BitsLd], size_t(kHead2BitsLd) * 4);
                    int* df0 = kt::dev_upload(f0);
                    const int Cn = 6;
                    const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                        for (int q = 0; q < Cn; ++q)
                            CK(head2(mh, XFmt::f32, dh, H, n, nullptr, K, nullptr, df0, d.out(), d.full, scr, s, true, false, nullptr, db));
                    }, 5);
                    us[c] = 1000.0 * t.best_ms / Cn;
                    CK(cudaFree(df0));
                }
                std::printf("SPEED bits N=%-2d head2 (C=128) no mask %7.1f us | row 0 a bitmask row: 50 %% %7.1f (%+6.1f), 5 %% "
                            "%7.1f (%+6.1f), 3 ids %7.1f (%+6.1f) | row 0 with logprobs (the full pass): no mask %7.1f, 50 %% "
                            "%7.1f (%+6.1f)\n",
                            n, us[0], us[1], us[1] - us[0], us[2], us[2] - us[0], us[3], us[3] - us[0], us[5], us[4], us[4] - us[5]);
                std::fflush(stdout);
            }
            CK(cudaFreeHost(hb));
        }
        for (void* p : {(void*)dh, (void*)dbits, (void*)dfr, (void*)dfrb, (void*)dbits1, (void*)dfr1}) CK(cudaFree(p));
        CK(cudaFree(screen_buf));
    }
    if (mode == "prof") {   // for Nsight Systems: a graph of head2 calls, N = 1 and 32, k = 20
        Dev d;
        float* dh = kt::dev_upload(std::vector<float>(hs.begin() + 34 * H, hs.begin() + 66 * H));
        for (int n : {1, 32})
            kt::time_graph([&](cudaStream_t s) {
                for (int q = 0; q < 3; ++q) CK(head2(m, XFmt::f32, dh, H, n, nullptr, 20, nullptr, nullptr, d.out(), d.full, scr, s, true));
            }, 2);
        CK(cudaFree(dh));
    }
    if (mode == "sweep") {   // pass-1 launch shapes
        Dev d;
        float* dh = kt::dev_upload(std::vector<float>(hs.begin() + 34 * H, hs.begin() + 66 * H));
        const int shapes[][3] = {{1, 2, 8}, {1, 4, 8}, {1, 8, 8}, {2, 2, 8}, {1, 2, 16}, {1, 4, 16}, {2, 4, 16}};
        for (const auto& sh : shapes)
            for (int n : {1, 8, 32}) {
                g_head2_p1_ctas = sh[0], g_head2_p1_warps = sh[1], g_head2_p1_g = sh[2];
                const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                    for (int q = 0; q < 6; ++q) CK(head2_scores(m, XFmt::f32, dh, H, n, nullptr, d.logits, V, scr, s, true));
                }, 5);
                std::printf("SWEEP pass 1 ctas/SM %d warps %d G %2d N=%-2d: %7.1f us (%5.1f GB/s)\n", sh[0], sh[1], sh[2], n,
                            1000.0 * t.best_ms / 6, double(V) * H / (t.best_ms / 6 * 1e6));
            }
        g_head2_p1_ctas = -1, g_head2_p1_warps = 4, g_head2_p1_g = 8;
        CK(cudaFree(dh));
    }
    if (do_speed) {
        Dev d;
        float* dh = kt::dev_upload(std::vector<float>(hs.begin() + 34 * H, hs.begin() + 66 * H));
        const int C = 6;
        const double b1 = double(V) * H, b2 = 2.0 * V * H;
        const int ns[6] = {1, 2, 4, 8, 16, 32};
        for (int i = 0; i < 6; ++i) {
            const int n = ns[i];
            double us[4];
            int c = 0;
            for (int K : {20, 1}) {
                const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                    for (int q = 0; q < C; ++q) CK(head2(m, XFmt::f32, dh, H, n, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, s, true));
                }, 5);
                us[c++] = 1000.0 * t.best_ms / C;
            }
            {
                const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                    for (int q = 0; q < C; ++q) CK(head2_scores(m, XFmt::f32, dh, H, n, nullptr, d.logits, V, scr, s, true));
                }, 5);
                us[c++] = 1000.0 * t.best_ms / C;
            }
            {
                const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                    for (int q = 0; q < C; ++q) CK(head2_full(m, XFmt::f32, dh, H, n, nullptr, 20, d.out(), scr, s, true));
                }, 5);
                us[c++] = 1000.0 * t.best_ms / C;
            }
            std::printf("SPEED head2 N=%-2d: k=20 %7.1f us/pass, k=1 %7.1f; pass 1 alone %7.1f (%5.1f GB/s); full two-plane %7.1f "
                        "(%5.1f GB/s)%s\n", n, us[0], us[1], us[2], b1 / (us[2] * 1e3), us[3], b2 / (us[3] * 1e3),
                        us1.empty() ? "" : "");
            if (!us1.empty())
                std::printf("SPEED   vs stage-1 head %7.1f us: saved %7.1f us per pass (k=20), %7.1f (k=1)\n", us1[i],
                            us1[i] - us[0], us1[i] - us[1]);
            std::fflush(stdout);
        }
        CK(cudaFree(dh));
    }
    CK(cudaFree(scr));
    CK(cudaFree(table));
    CK(cudaFree(dW));
    std::printf("%s\n", g_fail ? "FAILED" : "all checks ok");
    return g_fail;
}
