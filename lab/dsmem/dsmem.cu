// dsmem.cu - what summing partial tiles across a 4-CTA cluster costs through distributed shared memory (DSMEM), at
// the size of the hc prompt site's down product (docs/LEVERS.md 75): a tile of 128 W_down rows x 64 rows, six
// partials (segment x piece of the K-plan) held by the four CTAs of a cluster (one per stream), each CTA summing a
// quarter of the tile in the fixed order. Against the same sum through L2 (stores, cluster barrier, loads).
// 48 CTAs (12 clusters, one CTA per SM) of 256 threads; every variant repeats fill -> exchange -> sum in one launch.
#include "lab/common/lab.h"

#include <cmath>
#include <cstdint>

namespace {

constexpr int kThreads = 256, kCluster = 4, kTile = 128 * 64, kQuarter = kTile / kCluster;   // floats
constexpr int kSlotBytes = kTile * 4, kSliceBytes = kQuarter * 4;                              // 32 KB, 8 KB
constexpr int kParts = 6;
// Partial k = (segment, piece) of the K-plan: its stream (= the CTA that computes it), its slot there.
__host__ __device__ constexpr int owner_of(int k) { return (k + 1) / 2; }   // 0, 1, 1, 2, 2, 3
__host__ __device__ constexpr int slot_of(int k) { return k == 2 || k == 4 ? 1 : 0; }
__host__ __device__ constexpr int nslots(int q) { return q == 1 || q == 2 ? 2 : 1; }
// Receive slice of partial k in CTA q's buffer (push variant): the remote partials of q in k order.
__host__ __device__ constexpr int recv_of(int q, int k) {
    int r = 0;
    for (int j = 0; j < k; ++j) r += owner_of(j) != q;
    return r;
}
constexpr int kSmem = 2 * kSlotBytes + 4 * kSliceBytes;   // CTA 1 / 2: 2 own slots + 4 received slices (96 KB)
__constant__ float kSc[4] = {0.75f, 1.25f, 0.5f, 1.5f};   // per-stream scales of the z chain
const float kScH[4] = {0.75f, 1.25f, 0.5f, 1.5f};

__host__ __device__ inline float val(uint32_t rep, uint32_t c, uint32_t k, uint32_t e) {
    uint32_t x = e * 0x9E3779B1u + k * 0x85EBCA77u + c * 0xC2B2AE3Du + rep * 0x27D4EB2Fu;
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    return static_cast<float>(static_cast<int>(x >> 8)) * (1.0f / 8388608.0f) - 1.0f;   // exact in [-1, 1)
}

enum V : int { kSync, kLocal, kPull, kPush, kL2, kCount };
const char* kNames[kCount] = {"cluster barriers only", "local sum (fill + own smem)", "DSMEM pull ld.shared::cluster.v4",
                              "DSMEM push bulk copy 8 KB", "L2: st.global + ld.global.cg"};

__device__ __forceinline__ uint32_t sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t rank() {
    uint32_t r;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
__device__ __forceinline__ uint32_t cid() {
    uint32_t r;
    asm("mov.u32 %0, %%clusterid.x;" : "=r"(r));
    return r;
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t q) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(q));
    return r;
}
__device__ __forceinline__ void csync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ float4 lds(uint32_t a) {
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ float4 ldc(uint32_t a) {   // a: shared::cluster address (mapa)
    float4 v;
    asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void sts(uint32_t a, float4 v) {
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

template <int W>
__global__ void __cluster_dims__(kCluster, 1, 1) __launch_bounds__(kThreads, 1)
    sum_kernel(int reps, float* gbuf, float* out, unsigned* sink) {
    extern __shared__ __align__(128) uint8_t sm[];
    __shared__ __align__(8) uint64_t bar;
    const int tid = threadIdx.x;
    const uint32_t q = rank(), c = cid();
    const uint32_t base = sa(sm), recv = base + nslots(q) * kSlotBytes;
    if (W == kPush && tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&bar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    csync();
    if constexpr (W == kSync) {
        for (int rep = 0; rep < reps; ++rep) csync(), csync();
        return;
    }
    unsigned acc = 0;
    const int e0 = static_cast<int>(q) * kQuarter + tid * 8;   // this thread's 8 values of the CTA's quarter
    for (int rep = 0; rep < reps; ++rep) {
        // fill: the CTA's own partials, as the down product's epilogue would leave them
        for (int k = 0; k < kParts; ++k) {
            if (owner_of(k) != static_cast<int>(q)) continue;
#pragma unroll
            for (int i = 0; i < kTile / 4 / kThreads; ++i) {
                const int e = (i * kThreads + tid) * 4;
                const float4 v = make_float4(val(rep, c, k, e), val(rep, c, k, e + 1), val(rep, c, k, e + 2), val(rep, c, k, e + 3));
                if (W == kL2) *reinterpret_cast<float4*>(gbuf + (static_cast<size_t>(c) * kParts + k) * kTile + e) = v;
                else sts(base + slot_of(k) * kSlotBytes + 4 * e, v);
            }
        }
        if (W == kPush) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the fill before the bulk copies read it
            if (tid == 0)
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(&bar)),
                             "r"((kParts - nslots(q)) * kSliceBytes)
                             : "memory");
        }
        csync();
        if (W == kPush) {   // thread j < 3 nslots: own partial j / 3's slice for receiver (q + 1 + j % 3) % 4
            if (tid < 3 * nslots(q)) {
                int k = -1, n = 0;
                for (int j = 0; j < kParts; ++j)
                    if (owner_of(j) == static_cast<int>(q) && n++ == tid / 3) k = j;
                const uint32_t r = (q + 1 + tid % 3) % kCluster;
                const uint32_t src = base + slot_of(k) * kSlotBytes + r * kSliceBytes;
                const uint32_t dst = mapa(base + nslots(r) * kSlotBytes + recv_of(static_cast<int>(r), k) * kSliceBytes, r);
                asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
                             "r"(src), "r"(kSliceBytes), "r"(mapa(sa(&bar), r))
                             : "memory");
            }
            asm volatile(
                "{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" ::"r"(sa(&bar)),
                "r"(rep & 1)
                : "memory");
        }
        float z[8];
#pragma unroll
        for (int k = 0; k < kParts; ++k) {
            float4 a, b;
            const int o = owner_of(k);
            if (W == kL2) {
                const float* p = gbuf + (static_cast<size_t>(c) * kParts + k) * kTile + e0;
                a = __ldcg(reinterpret_cast<const float4*>(p)), b = __ldcg(reinterpret_cast<const float4*>(p + 4));
            } else if (W == kLocal || o == static_cast<int>(q)) {   // local: own slots only (timing baseline)
                const uint32_t p = base + (W == kLocal ? (k % nslots(q)) : slot_of(k)) * kSlotBytes + 4 * e0;
                a = lds(p), b = lds(p + 16);
            } else if (W == kPull) {
                const uint32_t p = mapa(base + slot_of(k) * kSlotBytes + 4 * e0, o);
                a = ldc(p), b = ldc(p + 16);
            } else {   // push: the received slice
                const uint32_t p = recv + recv_of(static_cast<int>(q), k) * kSliceBytes + 4 * (tid * 8);
                a = lds(p), b = lds(p + 16);
            }
            const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            const float s = kSc[o];
#pragma unroll
            for (int i = 0; i < 8; ++i) z[i] = k == 0 ? __fmul_rn(s, v[i]) : __fmaf_rn(s, v[i], z[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) acc ^= __float_as_uint(z[i]);
        if (rep == reps - 1)
#pragma unroll
            for (int i = 0; i < 8; ++i) out[static_cast<size_t>(c) * kTile + e0 + i] = z[i];
        csync();   // nobody refills a slot (or sends into one) another CTA still reads
    }
    if (acc == 0x9E3779B9u) sink[0] = acc;
}

template <int W>
lab::Timing run(int clusters, int reps, float* gbuf, float* out, unsigned* sink) {
    return lab::time_gpu([&] { sum_kernel<W><<<clusters * kCluster, kThreads, kSmem>>>(reps, gbuf, out, sink); }, 10);
}

template <int W>
void setup() {
    CK(cudaFuncSetAttribute(sum_kernel<W>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
}

}   // namespace

int main(int argc, char** argv) {
    const int clusters = argc > 1 ? std::atoi(argv[1]) : 12;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 2000;
    setup<kSync>(), setup<kLocal>(), setup<kPull>(), setup<kPush>(), setup<kL2>();
    {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(clusters * kCluster), cfg.blockDim = dim3(kThreads), cfg.dynamicSmemBytes = kSmem;
        int n = 0;
        CK(cudaOccupancyMaxActiveClusters(&n, sum_kernel<kPull>, &cfg));
        std::printf("clusters of 4 that fit at once: %d (launching %d), %d bytes of shared memory per CTA, %d reps\n", n,
                    clusters, kSmem, reps);
        if (n < clusters) std::printf("note: not all clusters are resident at once\n");
    }
    float *gbuf, *out;
    unsigned* sink;
    CK(cudaMalloc(&gbuf, static_cast<size_t>(clusters) * kParts * kSlotBytes));
    CK(cudaMalloc(&out, static_cast<size_t>(clusters) * kSlotBytes));
    CK(cudaMalloc(&sink, 4));
    // the reference: the z chain of the last rep, in the order of the partials
    std::vector<float> want(static_cast<size_t>(clusters) * kTile), got(want.size());
    for (int c = 0; c < clusters; ++c)
        for (int e = 0; e < kTile; ++e) {
            float z = 0.f;
            for (int k = 0; k < kParts; ++k) {
                const float v = val(static_cast<uint32_t>(reps - 1), static_cast<uint32_t>(c), static_cast<uint32_t>(k),
                                    static_cast<uint32_t>(e));
                const float s = kScH[owner_of(k)];
                z = k == 0 ? s * v : std::fma(s, v, z);
            }
            want[static_cast<size_t>(c) * kTile + e] = z;
        }
    int bad = 0;
    auto check = [&](int w) {
        CK(cudaMemset(out, 0, static_cast<size_t>(clusters) * kSlotBytes));
        switch (w) {
        case kPull: sum_kernel<kPull><<<clusters * kCluster, kThreads, kSmem>>>(reps, gbuf, out, sink); break;
        case kPush: sum_kernel<kPush><<<clusters * kCluster, kThreads, kSmem>>>(reps, gbuf, out, sink); break;
        default: sum_kernel<kL2><<<clusters * kCluster, kThreads, kSmem>>>(reps, gbuf, out, sink); break;
        }
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
        int diff = 0;
        for (size_t i = 0; i < got.size(); ++i) diff += std::memcmp(&got[i], &want[i], 4) != 0;
        std::printf("check %-40s %d of %zu values differ from the CPU's chain\n", kNames[w], diff, got.size());
        bad += diff != 0;
    };
    check(kPull), check(kPush), check(kL2);
    lab::Timing t[kCount];
    t[kSync] = run<kSync>(clusters, reps, gbuf, out, sink);
    t[kLocal] = run<kLocal>(clusters, reps, gbuf, out, sink);
    t[kPull] = run<kPull>(clusters, reps, gbuf, out, sink);
    t[kPush] = run<kPush>(clusters, reps, gbuf, out, sink);
    t[kL2] = run<kL2>(clusters, reps, gbuf, out, sink);
    CK(cudaGetLastError());
    // remote bytes per CTA and rep: CTA q reads the quarter of every partial it does not own (5, 4, 4, 5 of 8 KB)
    const double remote = (5 + 4 + 4 + 5) / 4.0 * kSliceBytes;
    for (int w = 0; w < kCount; ++w) {
        char name[96];
        std::snprintf(name, sizeof name, "%s (us per sum)", kNames[w]);
        lab::Timing u{t[w].best_ms * 1e3 / reps, t[w].median_ms * 1e3 / reps};   // us per rep, printed as "ms"
        std::printf("RESULT %-52s | best %7.3f us | median %7.3f us", name, u.best_ms, u.median_ms);
        if (w >= kPull) {
            const double extra = (t[w].best_ms - t[kLocal].best_ms) * 1e3 / reps;   // us over the local sum
            std::printf(" | +%6.3f us over local | %7.1f GB/s per SM remote", extra, extra > 0 ? remote / (extra * 1e3) : 0.0);
        }
        std::printf("\n");
    }
    std::printf("%s\n", bad ? "FAIL: a variant's sum differs" : "all variants equal the CPU's chain bit for bit");
    return bad ? 1 : 0;
}
