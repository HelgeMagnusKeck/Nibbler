// moe_a8_prompt.cuh - part of moe.cu (included inside its anonymous namespace, after ExpertTile): the W4A8 routed
// experts of moe_prompt() (stage 2 moe_a8) as one persistent kernel with the job list and waits of ExpertFusedT.
// The arithmetic is moe_a8.cuh's.
#pragma once

namespace a8 {

// ---- routed gate+up and down, one persistent kernel (the job list and waits of ExpertFusedT) ---------------------
struct Params {
    const ExpertTile* qt;
    const int* nq;
    int* qdone;
    unsigned* go;   // E2: set once (release) after the PDL wait, for the gated down kernel that follows (or nullptr)
    int L;
    const uint8_t* gc;
    const uint8_t* gs;
    const float* g2;
    const uint8_t* dc;
    const uint8_t* ds;
    const float* d2;
    const uint8_t* xq;   // [n][2048] lane order
    const uint8_t* xs;   // [n][64]
    const int* spair;
    uint8_t* hq;         // [slots][512] lane order
    uint8_t* hs;         // [slots][16]
    void* y;
};

struct Prep {
    const uint8_t* bq[kBN];
    const uint8_t* bs[kBN];
    const uint8_t* aw[8];
    const uint8_t* as[8];
    Job job;
};
constexpr int kSmem = kOffPrep + 2 * static_cast<int>(sizeof(Prep));

constexpr int kGu = 8, kDn = 16;
__device__ __forceinline__ bool empty(const Job& j) { return j.aux < 0; }
__device__ __forceinline__ bool down(const Job& j) { return j.aux >= 0 && (j.aux & 1); }

// W warps per CTA, each MI m16 tiles (W MI = 8: 128 weight rows) x the 64 columns; MINB CTAs per SM.
// FORM (MoeLayer::a8form, moe_a8.cuh): H4 gate+up and down, h as int8 rows, down on s8 x s8; E1 gate+up and down
// as W4A8, h as MXFP8 rows; E2 gate+up only, h stored as f16 (as ExpertFusedT stores it) for the A16 down product
// that follows (ExpertDnGatedT): its CTAs start as this kernel's CTAs leave (PDL, no PDL wait) and wait per tile for
// qdone as the down jobs here do.
// SIM (tests only, kern_moe_tests storea8): the cost of weights stored pre-converted instead of transcoded, H4 only:
// bit 0 the down weights as int8 + exponent bytes, bit 1 the gate+up weights as E4M3 + UE8M0. Such weights take
// 2x the code bytes: the kernel loads every A chunk twice (the second time from the neighbouring step) and reads a
// lane's fragments with two 16-byte loads, and skips the transcode (the values are garbage: timing only).
template <int YF, int W, int MI, int MINB, int FORM, int SIM = 0>
__global__ void __launch_bounds__(32 * W, MINB) expert_kernel(Params p) {
    static_assert(W * MI == 8);
    constexpr int kNT = 32 * W;
    extern __shared__ __align__(16) uint8_t sm[];
    ptx::pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    if (tid < 64) reinterpret_cast<uint2*>(sm + kOffLut)[tid] = lut_entry(static_cast<uint32_t>(tid));
    if constexpr (FORM == kH4)
        for (int i = tid; i < kLut8; i += kNT) reinterpret_cast<uint2*>(sm + kOffLut8)[i] = lut8_entry(i);
    ptx::pdl_wait();
    if (FORM == kE2 && blockIdx.x == 0 && tid == 0 && p.go) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(p.go) : "memory");
    const int Q = *p.nq, G = static_cast<int>(gridDim.x);
    const int J = FORM != kE2 ? kGu * p.L + (kGu + kDn) * max(Q - p.L, 0) + kDn * min(Q, p.L) : kGu * Q;
    const int njobs = (J + G - 1) / G * G;
    const int mine = njobs > static_cast<int>(blockIdx.x) ? (njobs - 1 - static_cast<int>(blockIdx.x)) / G + 1 : 0;
    if (mine == 0) return;
    auto job_at = [&](int i) -> Job {
        const int r = i / G;
        i = r * G + (i - r * G + 7 * r) % G;
        if (i >= J) return Job{0, 0, -1};
        auto gu = [&](int q, int m) { return q < Q ? Job{m * 8, p.qt[q].n0, 2 * q} : Job{0, 0, -1}; };
        auto dn = [&](int q, int m) { return Job{m * 8, p.qt[q].n0, 2 * q + 1}; };
        if (FORM == kE2 || i < kGu * p.L) return gu(i / kGu, i % kGu);
        i -= kGu * p.L;
        constexpr int B = kGu + kDn;
        const int mid = max(Q - p.L, 0);
        if (i < B * mid) {
            const int b = i / B, rr = i - b * B;
            return rr < kGu ? gu(p.L + b, rr) : dn(b, rr - kGu);
        }
        i -= B * mid;
        return dn(mid + i / kDn, i % kDn);
    };
    auto ksteps = [](const Job& j) { return empty(j) || (j.aux & 1) ? kMoeInner / 64 : kMoeHidden / 64; };

    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    Prep* prep = reinterpret_cast<Prep*>(sm + kOffPrep);
    auto prepare = [&](int j) {
        if (tid >= 64) return;
        Prep& pp = prep[j & 1];
        const Job jb = job_at(static_cast<int>(blockIdx.x) + j * G);
        const uint8_t *bq = nullptr, *bs = nullptr;
        if (!empty(jb)) {
            const ExpertTile q = p.qt[jb.aux >> 1];
            const int c = jb.n0 + tid;
            if (c < q.nend) {
                if (jb.aux & 1) {
                    const size_t slot = static_cast<size_t>(q.base + c);
                    bq = p.hq + slot * kHRow, bs = p.hs + slot * kHScale;
                } else {
                    const size_t tok = static_cast<size_t>(p.spair[q.base + c] >> 3);
                    bq = p.xq + tok * kXRow, bs = p.xs + tok * kXScale;
                }
            }
            if (tid < 8) {
                const size_t e = static_cast<size_t>(q.e);
                const int m16 = jb.m16_0 + tid;
                const TileRef tr = jb.aux & 1 ? tile_nvfp4(p.dc + e * kMoeDnCodeBytes, p.ds + e * kMoeDnScaleBytes, kMoeInner, m16)
                                              : tile_nvfp4(p.gc + e * kMoeGuCodeBytes, p.gs + e * kMoeGuScaleBytes, kMoeHidden, m16);
                pp.aw[tid] = tr.w, pp.as[tid] = tr.s;
            }
        } else if (tid < 8) {
            pp.aw[tid] = nullptr, pp.as[tid] = nullptr;
        }
        pp.bq[tid] = bq, pp.bs[tid] = bs;
        if (tid == 0) pp.job = jb;
    };

    // Copy plan (item q = tid + i NT): B row q / 4, chunk q % 4 (64 B per step); A tile q / 32, chunk q % 32 (512 B
    // per step); A scales every 4 steps (q < 128: tile q / 16, chunk q % 16); B scales every 8 steps (q < 64: row q).
    constexpr int NC = 256 / kNT, NSA = (128 + kNT - 1) / kNT;
    const uint8_t* safe = nullptr;
    int lj = 0, lst = 0, lslot = 0, lgA = 0, lgB = 0, lsteps = 32, pq = 0;
    bool ldup = false;   // SIM: the job's weights count as stored (2x the code bytes)
    const uint8_t *bsrc[NC], *asrc[NC], *sasrc[NSA], *sbsrc = nullptr;
    bool bok[NC], aok[NC], saok[NSA], sbok = false;
    auto refresh = [&]() {
        const Prep& pp = prep[lj & 1];
        pq = lj + 1;
        const Job jb = pp.job;
        if (down(jb)) {   // one thread spins (acquire), the barrier passes the order on
            if (tid == 0) {
                const int* q = p.qdone + (jb.aux >> 1);
                int v;
                for (;;) {
                    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(q) : "memory");
                    if (v >= kGu) break;
                    __nanosleep(200);
                }
            }
            __syncthreads();
        }
        lsteps = ksteps(jb);
        if constexpr (SIM != 0) ldup = !empty(jb) && (down(jb) ? (SIM & 1) : (SIM & 2));
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int q = tid + i * kNT;
            const uint8_t* bq = pp.bq[q >> 2];
            bok[i] = bq != nullptr, bsrc[i] = bok[i] ? bq + (q & 3) * 16 : safe;
            const uint8_t* aw = pp.aw[q >> 5];
            aok[i] = aw != nullptr, asrc[i] = aok[i] ? aw + (q & 31) * 16 : safe;
        }
#pragma unroll
        for (int i = 0; i < NSA; ++i) {
            const int q = tid + i * kNT;
            if (q >= 128) break;
            const uint8_t* as = pp.as[q >> 4];
            saok[i] = as != nullptr, sasrc[i] = saok[i] ? as + (q & 15) * 16 : safe;
        }
        if (tid < 64) {
            const uint8_t* bs = pp.bs[tid];
            sbok = bs != nullptr, sbsrc = sbok ? bs : safe;
        }
    };
    auto load_next = [&]() {
        if (lst == 0) refresh();
        const uint32_t sb = sbase + lslot * kStage;
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int q = tid + i * kNT;
            tilecore::cp16(sb + kABytes + q * 16, bsrc[i] + lst * 64, bok[i]);   // row q / 4 at 64 (q / 4) + 16 (q % 4)
            tilecore::cp16(sb + q * 16, asrc[i] + lst * 512, aok[i]);
            if constexpr (SIM != 0)
                if (ldup) tilecore::cp16(sb + q * 16, asrc[i] + lst * 512 + (lst + 1 < lsteps ? 512 : -512), aok[i]);
        }
        if ((lst & 3) == 0) {
#pragma unroll
            for (int i = 0; i < NSA; ++i) {
                const int q = tid + i * kNT;
                if (q < 128) tilecore::cp16(sbase + kOffRA + (lgA & 1) * 2048 + q * 16, sasrc[i] + (lst >> 2) * 256, saok[i]);
            }
            ++lgA;
        }
        if ((lst & 7) == 0) {
            if (tid < 64) tilecore::cp16(sbase + kOffRB + (lgB & 1) * 1024 + tid * 16, sbsrc + (lst >> 3) * 16, sbok);
            ++lgB;
        }
        if (++lslot == kST) lslot = 0;
        if (++lst == lsteps) lst = 0, ++lj;
    };

    float cur[MI][kNI][4];
    auto zero = [&]() {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni) cur[mi][ni][0] = cur[mi][ni][1] = cur[mi][ni][2] = cur[mi][ni][3] = 0.f;
    };
    zero();
    const uint2* lut = reinterpret_cast<const uint2*>(sm + kOffLut);
    const uint2* lut8 = reinterpret_cast<const uint2*>(sm + kOffLut8);
    int cgA = 0, cgB = 0, na = 0;
    // H4 down jobs: int8 weights (tc_i8) x int8 h, the blocks' scales in the accumulation (acc_i8). The h scale bytes
    // of the lane's epilogue columns (2t, 2t + 1 of each n8 tile): steps st0, st0 + 1, half steps 0, 1.
    auto compute2_i8 = [&](int s0, int s1, int st0) {
        const uint8_t* hbp = sm + kOffRB + (cgB & 1) * 1024 + 2 * t * 16 + (st0 & 7) * 2;
        tilecore::sfor<2>([&](auto uu) {
            constexpr int u = decltype(uu)::value;
            const int st = st0 + u;
            const uint8_t* As = sm + (u ? s1 : s0) * kStage;
            const uint8_t* Bs = As + kABytes;
            uint32_t A0[MI][4], A1[MI][4];
            float e[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int tl = w * MI + mi;
                const uint4 wv = *reinterpret_cast<const uint4*>(As + tl * 512 + lane * 16);
                const uint32_t s4 = *reinterpret_cast<const uint32_t*>(sm + kOffRA + (cgA & 1) * 2048 + tl * 256 + (2 * g + (t >> 1)) * 16 + (st & 3) * 4);
                if constexpr ((SIM & 1) != 0) {   // stored int8: the fragments as loaded, the exponents as bytes
                    const uint4 w2 = *reinterpret_cast<const uint4*>(As + tl * 512 + (lane ^ 16) * 16);
                    A0[mi][0] = wv.x, A0[mi][1] = wv.y, A0[mi][2] = wv.z, A0[mi][3] = wv.w;
                    A1[mi][0] = w2.x, A1[mi][1] = w2.y, A1[mi][2] = w2.z, A1[mi][3] = w2.w;
#pragma unroll
                    for (int i = 0; i < 4; ++i) e[mi][i] = __uint_as_float(((s4 >> (8 * i)) & 0x3fu | 0x60u) << 23);
                } else {
                    tc_i8(wv, s4, lut8, A0[mi], A1[mi], e[mi]);
                }
            }
            auto mmas = [&](auto nn) {
                constexpr int NN = decltype(nn)::value;
#pragma unroll
                for (int ni = 0; ni < NN; ++ni) {
                    const uint4 bv = *reinterpret_cast<const uint4*>(Bs + (ni * 8 + g) * 64 + t * 16);
                    uint32_t d[MI][2][4];   // every mma of the n8 tile first, then their scaling
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        mma_i8(d[mi][0], A0[mi][0], A0[mi][1], A0[mi][2], A0[mi][3], bv.x, bv.y);
                        mma_i8(d[mi][1], A1[mi][0], A1[mi][1], A1[mi][2], A1[mi][3], bv.z, bv.w);
                    }
                    const uint32_t hb0 = *reinterpret_cast<const uint32_t*>(hbp + ni * 128);
                    const uint32_t hb1 = *reinterpret_cast<const uint32_t*>(hbp + ni * 128 + 16);
                    const float h00 = sbyte(hb0, 2 * u), h01 = sbyte(hb1, 2 * u);
                    const float h10 = sbyte(hb0, 2 * u + 1), h11 = sbyte(hb1, 2 * u + 1);
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        acc_i8(cur[mi][ni], d[mi][0], e[mi][0], e[mi][1], h00, h01);
                        acc_i8(cur[mi][ni], d[mi][1], e[mi][2], e[mi][3], h10, h11);
                    }
                }
            };
            if (na >= kNI) mmas(std::integral_constant<int, kNI>{});
            else tilecore::sfor<kNI>([&](auto k) {
                if constexpr (decltype(k)::value > 0)
                    if (na == decltype(k)::value) mmas(k);
            });
            if ((st & 3) == 3) ++cgA;
        });
        if ((st0 & 7) == 6) ++cgB;
    };
    // Two K steps st0, st0 + 1 (st0 even) from stage slots s0, s1.
    auto compute2 = [&](int s0, int s1, int st0) {
        uint32_t sbw[kNI];
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni)
            sbw[ni] = *reinterpret_cast<const uint32_t*>(sm + kOffRB + (cgB & 1) * 1024 + (ni * 8 + g) * 16 + ((st0 & 7) >> 1) * 4);
        tilecore::sfor<2>([&](auto uu) {
            constexpr int u = decltype(uu)::value;
            const int st = st0 + u;
            const uint8_t* As = sm + (u ? s1 : s0) * kStage;
            const uint8_t* Bs = As + kABytes;
            uint32_t A0[MI][4], A1[MI][4], sa[MI];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int tl = w * MI + mi;
                const uint4 wv = *reinterpret_cast<const uint4*>(As + tl * 512 + lane * 16);
                const uint32_t s4 = *reinterpret_cast<const uint32_t*>(sm + kOffRA + (cgA & 1) * 2048 + tl * 256 + (2 * g + (t >> 1)) * 16 + (st & 3) * 4);
                uint32_t r01, r23;
                if constexpr ((SIM & 2) != 0) {   // stored E4M3 + UE8M0: the fragments and the scale bytes as loaded
                    const uint4 w2 = *reinterpret_cast<const uint4*>(As + tl * 512 + (lane ^ 16) * 16);
                    A0[mi][0] = wv.x, A0[mi][1] = wv.y, A0[mi][2] = wv.z, A0[mi][3] = wv.w;
                    A1[mi][0] = w2.x, A1[mi][1] = w2.y, A1[mi][2] = w2.z, A1[mi][3] = w2.w;
                    sa[mi] = (s4 & 0x3f3fu) | 0x6060u;
                    continue;
                }
                wscale(s4, t, r01, r23, sa[mi]);
                tc8(wv.x, lut[r01 & 0xffu], A0[mi][0], A0[mi][2]);
                tc8(wv.y, lut[r23 & 0xffu], A0[mi][1], A0[mi][3]);
                tc8(wv.z, lut[r01 >> 8], A1[mi][0], A1[mi][2]);
                tc8(wv.w, lut[r23 >> 8], A1[mi][1], A1[mi][3]);
            }
            auto mmas = [&](auto nn) {
                constexpr int NN = decltype(nn)::value;
#pragma unroll
                for (int ni = 0; ni < NN; ++ni) {
                    const uint4 bv = *reinterpret_cast<const uint4*>(Bs + (ni * 8 + g) * 64 + t * 16);
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi)
                        mma8<0, 2 * u>(cur[mi][ni], A0[mi][0], A0[mi][1], A0[mi][2], A0[mi][3], bv.x, bv.y, sa[mi], sbw[ni]);
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi)
                        mma8<1, 2 * u + 1>(cur[mi][ni], A1[mi][0], A1[mi][1], A1[mi][2], A1[mi][3], bv.z, bv.w, sa[mi], sbw[ni]);
                }
            };
            if (na >= kNI) mmas(std::integral_constant<int, kNI>{});
            else tilecore::sfor<kNI>([&](auto k) {
                if constexpr (decltype(k)::value > 0)
                    if (na == decltype(k)::value) mmas(k);
            });
            if ((st & 3) == 3) ++cgA;
        });
        if ((st0 & 7) == 6) ++cgB;
    };

    prepare(0);
    __syncthreads();
    safe = p.gc;   // any valid address: zero-filling copies read nothing
#pragma unroll
    for (int s = 0; s < kLA; ++s) {
        if (lj < mine) load_next();
        tilecore::cp_commit();
    }
    auto prep_next = [&]() {
        if (pq > 0 && pq < mine) prepare(pq);
        pq = 0;
    };
    prep_next();
    int slot = 0;
    auto publish = [&]() {
        tilecore::cp_wait<kLA - kU>();
        __syncthreads();
    };
    float* wmax = reinterpret_cast<float*>(sm + kOffWmax);
    float* invs = reinterpret_cast<float*>(sm + kOffInv);
    Job prev{0, 0, -1};
    for (int j = 0; j < mine; ++j) {
        publish();
        if (j > 0 && tid == kNT - 32 && !empty(prev) && !(prev.aux & 1))
            asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.qdone + (prev.aux >> 1)) : "memory");
        const Job jb = prep[j & 1].job;
        const ExpertTile q = empty(jb) ? ExpertTile{0, 0, 0, 0} : p.qt[jb.aux >> 1];
        na = empty(jb) ? 0 : min(kNI, (q.nend - jb.n0 + 7) >> 3);
        const int nst = ksteps(jb);
        for (int st = 0; st < nst; st += kU) {
            if (st > 0) publish();
#pragma unroll
            for (int u = 0; u < kU; ++u) {
                if (lj < mine) load_next();
                tilecore::cp_commit();
            }
            const int s0 = slot, s1 = slot + 1 == kST ? 0 : slot + 1;
            if (FORM == kH4 && down(jb)) compute2_i8(s0, s1, st);
            else compute2(s0, s1, st);
            slot = s1 + 1 == kST ? 0 : s1 + 1;
            prep_next();
        }
        if (!empty(jb)) {
            if (jb.aux & 1) {   // down: y = c_d sum, by pair
                const float sc = p.d2[q.e];
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                    for (int pp = 0; pp < 2; ++pp) {
                        const int c = jb.n0 + ni * 8 + 2 * t + pp;
                        if (c >= q.nend) continue;
                        const size_t o = static_cast<size_t>(p.spair[q.base + c]) * kMoeHidden + 16 * (jb.m16_0 + w * MI) + g;
#pragma unroll
                        for (int mi = 0; mi < MI; ++mi) {
                            y_store(p.y, o + 16 * mi, YF, sc * cur[mi][ni][pp]);
                            y_store(p.y, o + 16 * mi + 8, YF, sc * cur[mi][ni][pp + 2]);
                        }
                    }
            } else if constexpr (FORM == kE2) {   // gate+up, E2: h = f16(silu(c g) (c u)) by slot, as ExpertFusedT
                const float sc = p.g2[q.e];
                uint16_t* h16 = reinterpret_cast<uint16_t*>(p.hq);
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                        for (int pp = 0; pp < 2; ++pp) {
                            const int c = jb.n0 + ni * 8 + 2 * t + pp;
                            if (c < q.nend)
                                h16[static_cast<size_t>(q.base + c) * kMoeInner + 8 * (jb.m16_0 + w * MI + mi) + g] =
                                    to_f16(silu(sc * cur[mi][ni][pp]) * (sc * cur[mi][ni][pp + 2]));
                        }
            } else {   // gate+up: h = silu(c g) (c u), quantised per 32 units (m16 tiles 0-3 and 4-7 of the job): MXFP8
                       // (E1), int8 of the f16 value (H4)
                const float sc = p.g2[q.e];
                float hv[MI][kNI][2];
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                        for (int pp = 0; pp < 2; ++pp) {
                            float h = silu(sc * cur[mi][ni][pp]) * (sc * cur[mi][ni][pp + 2]);
                            if constexpr (FORM == kH4) h = h16r(h);
                            hv[mi][ni][pp] = h;
                            float a = fabsf(h);
                            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
                            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
                            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
                            if (g == 0) wmax[(w * MI + mi) * kBN + ni * 8 + 2 * t + pp] = a;
                        }
                __syncthreads();
                const int m = jb.m16_0 >> 3;   // the job's 64 units = down's K step m
                for (int i = tid; i < 128; i += kNT) {
                    const int blk = i >> 6, c = i & 63;
                    const float* wm = wmax + 4 * blk * kBN + c;
                    const float a = fmaxf(fmaxf(wm[0], wm[kBN]), fmaxf(wm[2 * kBN], wm[3 * kBN]));
                    invs[blk * kBN + c] = FORM == kH4 ? i8_inv(a) : a > 0.f ? mx_inv(mx_k(a)) : 0.f;
                    if (jb.n0 + c < q.nend)
                        p.hs[static_cast<size_t>(q.base + jb.n0 + c) * kHScale + 2 * m + blk] =
                            static_cast<uint8_t>(FORM == kH4 ? i8_byte(a) : mx_byte(a));
                }
                __syncthreads();
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const int tl = w * MI + mi, blk = tl >> 2;
#pragma unroll
                    for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                        for (int pp = 0; pp < 2; ++pp) {
                            const int cl = ni * 8 + 2 * t + pp, c = jb.n0 + cl;
                            const uint32_t b = FORM == kH4 ? i8_code(hv[mi][ni][pp], invs[blk * kBN + cl])
                                                           : e4m3x2_from_f32(hv[mi][ni][pp] * invs[blk * kBN + cl], 0.f) & 0xffu;
                            const uint32_t pr = b | __shfl_down_sync(0xffffffffu, b, 4) << 8;     // units g, g + 1
                            const uint32_t wd = pr | __shfl_down_sync(0xffffffffu, pr, 8) << 16;  // g .. g + 3
                            if ((g & 3) == 0 && c < q.nend)
                                *reinterpret_cast<uint32_t*>(p.hq + static_cast<size_t>(q.base + c) * kHRow + m * 64 + (tl & 3) * 16 + 8 * blk + g) = wd;
                        }
                }
            }
        }
        prev = jb;
        zero();
    }
    __syncthreads();
    if (tid == kNT - 32 && !empty(prev) && !(prev.aux & 1))
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.qdone + (prev.aux >> 1)) : "memory");
    tilecore::cp_wait<0>();
}

}  // namespace a8
