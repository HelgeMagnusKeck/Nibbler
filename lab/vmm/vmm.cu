// vmm.cu - lever 50: can the KV pool's memory be mapped on demand with CUDA's virtual memory management on this
// machine? What a map and an unmap of device memory cost (host time; whether they wait for GPU work that is running),
// whether a captured graph that reads the range stays valid when chunks under it are unmapped and mapped again, how
// fast it reads while chunks beside it are mapped and unmapped, and how fast the GPU reads mapped chunks against
// cudaMalloc memory. One process, all parts, well under a minute.
//
// usage: lab_vmm [GiB]   the size of the read tests (default 2; at least 0.5)
// The driver API comes through the runtime's entry points (cudaGetDriverEntryPointByVersion): no driver library is
// linked, as in the engine.
#include "lab/common/lab.h"

#include <cuda.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <thread>

namespace {

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class F>
F drv(const char* name) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) != cudaSuccess || !p) {
        std::fprintf(stderr, "driver entry point %s missing\n", name);
        std::exit(1);
    }
    return reinterpret_cast<F>(p);
}
struct Vmm {
    decltype(&::cuMemCreate) create = drv<decltype(&::cuMemCreate)>("cuMemCreate");
    decltype(&::cuMemAddressReserve) reserve = drv<decltype(&::cuMemAddressReserve)>("cuMemAddressReserve");
    decltype(&::cuMemMap) map = drv<decltype(&::cuMemMap)>("cuMemMap");
    decltype(&::cuMemSetAccess) access = drv<decltype(&::cuMemSetAccess)>("cuMemSetAccess");
    decltype(&::cuMemGetAllocationGranularity) gran = drv<decltype(&::cuMemGetAllocationGranularity)>("cuMemGetAllocationGranularity");
    decltype(&::cuMemUnmap) unmap = drv<decltype(&::cuMemUnmap)>("cuMemUnmap");
    decltype(&::cuMemRelease) release = drv<decltype(&::cuMemRelease)>("cuMemRelease");
    decltype(&::cuMemAddressFree) addr_free = drv<decltype(&::cuMemAddressFree)>("cuMemAddressFree");
    decltype(&::cuDeviceGetAttribute) attr = drv<decltype(&::cuDeviceGetAttribute)>("cuDeviceGetAttribute");
};
Vmm* V = nullptr;

#define DK(x)                                                                                    \
    do {                                                                                         \
        CUresult r_ = (x);                                                                       \
        if (r_ != CUDA_SUCCESS) {                                                                \
            std::fprintf(stderr, "%s:%d %s: driver code %d\n", __FILE__, __LINE__, #x, (int)r_); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

CUmemAllocationProp dev_prop() {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
    return p;
}
const CUmemAccessDesc kRw = {{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};

// One chunk: create, map at va, set access (the three calls a grow makes); times in us.
struct MapTimes {
    double create = 0, map = 0, access = 0;
};
CUmemGenericAllocationHandle map_chunk(CUdeviceptr va, size_t bytes, MapTimes* t = nullptr) {
    const CUmemAllocationProp prop = dev_prop();
    CUmemGenericAllocationHandle h;
    const double t0 = now_us();
    DK(V->create(&h, bytes, &prop, 0));
    const double t1 = now_us();
    DK(V->map(va, bytes, 0, h, 0));
    const double t2 = now_us();
    DK(V->access(va, bytes, &kRw, 1));
    const double t3 = now_us();
    if (t) t->create += t1 - t0, t->map += t2 - t1, t->access += t3 - t2;
    return h;
}
// Unmap, then release the handle (the physical memory goes when both are done); times in us.
void unmap_chunk(CUdeviceptr va, size_t bytes, CUmemGenericAllocationHandle h, double* t_unmap = nullptr,
                 double* t_release = nullptr) {
    const double t0 = now_us();
    DK(V->unmap(va, bytes));
    const double t1 = now_us();
    DK(V->release(h));
    const double t2 = now_us();
    if (t_unmap) *t_unmap += t1 - t0;
    if (t_release) *t_release += t2 - t1;
}

double free_gib() {
    size_t f = 0, t = 0;
    CK(cudaMemGetInfo(&f, &t));
    return f / 1073741824.0;
}

__global__ void spin_kernel(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}

__host__ __device__ inline unsigned pattern(uint64_t i) {
    uint64_t x = i * 0x9E3779B97F4A7C15ull;
    return (unsigned)(x >> 32) ^ (unsigned)x;
}
// word w of page p holds pattern(seed * 2^40 + p * words + w)
__global__ void fill_pages(unsigned* base, size_t page_words, int first, int count, uint64_t seed) {
    const size_t n = page_words * (size_t)count;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const size_t gw = (size_t)first * page_words + i;
        base[gw] = pattern((seed << 40) + gw);
    }
}

// The KV-like read: blockIdx.y is a page of the table, blockIdx.x splits it; 16-byte streaming loads, every word
// summed (a wrapping sum, so the order does not matter and a wrong address shows).
__global__ void gather_pages(const uint4* __restrict__ base, const int* __restrict__ table, size_t page_vec,
                             unsigned long long* sum) {
    const uint4* p = base + (size_t)table[blockIdx.y] * page_vec;
    unsigned long long acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < page_vec; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 a = __ldcs(p + i);
        acc += (unsigned long long)a.x + a.y + a.z + a.w;
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(sum, acc);
}
// What gather_pages must find: the same sum from the pattern alone (no memory read).
__global__ void expect_pages(const int* __restrict__ table, int pages, size_t page_words, const uint64_t* seed_of_page,
                             unsigned long long* sum) {
    unsigned long long acc = 0;
    const size_t n = page_words * (size_t)pages;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const int pg = table[i / page_words];
        const size_t gw = (size_t)pg * page_words + i % page_words;
        acc += pattern((seed_of_page[pg] << 40) + gw);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(sum, acc);
}
__global__ void tiny_kernel(unsigned* p) {
    if (threadIdx.x == 0) p[0] += 1;
}

int g_sms = 0;
unsigned* g_scratch = nullptr;

// ------------------------------------------------------------------------------------------------ 1. machine facts
size_t part_info() {
    CUdevice d = 0;
    int vmm = -1, gdr = -1;
    DK(V->attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, d));
    DK(V->attr(&gdr, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, d));
    const CUmemAllocationProp prop = dev_prop();
    size_t gmin = 0, grec = 0;
    DK(V->gran(&gmin, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    DK(V->gran(&grec, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("%s cc %d.%d, %d SMs; VMM %d, RDMA with VMM %d; device granularity minimum %zu KiB, recommended %zu KiB; "
                "free %.2f GiB\n",
                p.name, p.major, p.minor, g_sms, vmm, gdr, gmin >> 10, grec >> 10, free_gib());
    if (!vmm) {
        std::printf("RESULT vmm                                          | not supported here\n");
        std::exit(0);
    }
    return gmin;
}

// ------------------------------------------------------------------------------------------------ 2. map costs
// Chunks of 2..512 MiB, 1 GiB of each size: create + map + set access, zero (cudaMemsetAsync, as the engine would a
// fresh chunk), unmap + release. Mean and worst per chunk, host time. Free memory before, mapped, after.
void part_costs(size_t gran) {
    const size_t total = 1ull << 30;
    CUdeviceptr va = 0;
    DK(V->reserve(&va, total, 0, 0, 0));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (size_t mib : {2, 8, 32, 128, 512}) {
        const size_t c = std::max(mib << 20, gran);
        const int n = (int)(total / c);
        std::vector<CUmemGenericAllocationHandle> h((size_t)n);
        MapTimes t;
        double worst_map = 0, t_zero = 0, t_un = 0, t_rel = 0, worst_un = 0;
        const double f0 = free_gib();
        for (int i = 0; i < n; ++i) {
            MapTimes one;
            h[(size_t)i] = map_chunk(va + (size_t)i * c, c, &one);
            t.create += one.create, t.map += one.map, t.access += one.access;
            worst_map = std::max(worst_map, one.create + one.map + one.access);
        }
        const double f1 = free_gib();
        double z0 = now_us();
        for (int i = 0; i < n; ++i) CK(cudaMemsetAsync((void*)(va + (size_t)i * c), 0, c, s));
        CK(cudaStreamSynchronize(s));
        t_zero = now_us() - z0;
        for (int i = 0; i < n; ++i) {
            double u = 0;
            unmap_chunk(va + (size_t)i * c, c, h[(size_t)i], &u, &t_rel);
            t_un += u;
            worst_un = std::max(worst_un, u);
        }
        const double f2 = free_gib();
        char name[96];
        std::snprintf(name, sizeof name, "map %3zu MiB x %d", c >> 20, n);
        std::printf("RESULT %-44s | per chunk: create %8.1f us, map %6.1f us, access %7.1f us, total %8.1f us (worst %8.1f); "
                    "zero %7.1f us; unmap %7.1f us (worst %8.1f), release %7.1f us | %.2f GB/s mapped | free %.2f -> %.2f -> %.2f GiB\n",
                    name, t.create / n, t.map / n, t.access / n, (t.create + t.map + t.access) / n, worst_map, t_zero / n,
                    t_un / n, worst_un, t_rel / n, total / ((t.create + t.map + t.access) * 1e3), f0, f1, f2);
    }
    // set access once over many mappings (a grow of several chunks with one call)
    {
        const size_t c = std::max(size_t{2} << 20, gran);
        const int n = (int)(total / c);
        std::vector<CUmemGenericAllocationHandle> h((size_t)n);
        const CUmemAllocationProp prop = dev_prop();
        const double t0 = now_us();
        for (int i = 0; i < n; ++i) {
            DK(V->create(&h[(size_t)i], c, &prop, 0));
            DK(V->map(va + (size_t)i * c, c, 0, h[(size_t)i], 0));
        }
        const double t1 = now_us();
        DK(V->access(va, total, &kRw, 1));
        const double t2 = now_us();
        for (int i = 0; i < n; ++i) unmap_chunk(va + (size_t)i * c, c, h[(size_t)i]);
        std::printf("RESULT %-44s | create + map %.1f us per chunk, one set access over %d chunks %.1f us (%.2f us per chunk)\n",
                    "map 2 MiB, one set access", (t1 - t0) / n, n, t2 - t1, (t2 - t1) / n);
    }
    DK(V->addr_free(va, total));
    CK(cudaStreamDestroy(s));
}

// ------------------------------------------------------------------------------------------------ 3. beside running work
// A kernel spins ~300 ms on its stream; meanwhile the host maps a chunk, sets access, unmaps another chunk (mapped
// before the kernel started) and releases it. If a call returns while the kernel still runs, it did not wait for it.
void part_beside(size_t gran) {
    int khz = 0;
    CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
    const long long cycles = (long long)khz * 300;   // ~300 ms
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CUdeviceptr va = 0;
    const size_t total = 256ull << 20;
    DK(V->reserve(&va, total, 0, 0, 0));
    for (size_t mib : {2, 32}) {
        const size_t c = std::max(mib << 20, gran);
        CUmemGenericAllocationHandle old = map_chunk(va, c);   // mapped before the kernel
        CK(cudaDeviceSynchronize());
        const double k0 = now_us();
        spin_kernel<<<1, 32, 0, s>>>(cycles);
        CK(cudaGetLastError());
        // wait until the kernel surely runs
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const CUmemAllocationProp prop = dev_prop();
        CUmemGenericAllocationHandle h;
        double t0 = now_us();
        DK(V->create(&h, c, &prop, 0));
        double t1 = now_us();
        DK(V->map(va + c, c, 0, h, 0));
        double t2 = now_us();
        DK(V->access(va + c, c, &kRw, 1));
        double t3 = now_us();
        const bool run_a = cudaStreamQuery(s) == cudaErrorNotReady;
        DK(V->unmap(va, c));
        double t4 = now_us();
        DK(V->release(old));
        double t5 = now_us();
        const bool run_b = cudaStreamQuery(s) == cudaErrorNotReady;
        CK(cudaStreamSynchronize(s));
        const double k1 = now_us();
        char name[96];
        std::snprintf(name, sizeof name, "beside a running kernel, %zu MiB", c >> 20);
        std::printf("RESULT %-44s | create %.1f, map %.1f, access %.1f us (kernel running after: %s); unmap %.1f, release %.1f us "
                    "(kernel running after: %s); kernel took %.1f ms from launch\n",
                    name, t1 - t0, t2 - t1, t3 - t2, run_a ? "yes" : "NO", t4 - t3, t5 - t4, run_b ? "yes" : "NO",
                    (k1 - k0) / 1e3);
        DK(V->unmap(va + c, c));
        DK(V->release(h));
    }
    DK(V->addr_free(va, total));
    CK(cudaStreamDestroy(s));
}

// ------------------------------------------------------------------------------------------------ 4. read speed, graphs
struct Pool {
    CUdeviceptr va = 0;      // 0: cudaMalloc memory in dptr
    void* dptr = nullptr;
    size_t bytes = 0;        // reserved / allocated
    size_t chunk = 0;        // mapped in chunks of this size
    std::vector<CUmemGenericAllocationHandle> h;
    void* base() const { return va ? (void*)va : dptr; }
};
Pool make_pool(size_t bytes, size_t chunk) {   // chunk 0: cudaMalloc
    Pool p;
    if (!chunk) {
        p.bytes = bytes;
        CK(cudaMalloc(&p.dptr, bytes));
        return p;
    }
    p.bytes = (bytes + chunk - 1) / chunk * chunk;
    p.chunk = chunk;
    DK(V->reserve(&p.va, p.bytes, 0, 0, 0));
    for (size_t o = 0; o < p.bytes; o += chunk) p.h.push_back(map_chunk(p.va + o, chunk));
    return p;
}
void free_pool(Pool& p) {
    if (!p.va) {
        CK(cudaFree(p.dptr));
    } else {
        for (size_t i = 0; i < p.h.size(); ++i) unmap_chunk(p.va + i * p.chunk, p.chunk, p.h[i]);
        DK(V->addr_free(p.va, p.bytes));
    }
    p = Pool{};
}

struct Gather {
    int pages = 0;
    size_t page_bytes = 0;
    int* table = nullptr;              // device, a random order of all pages
    uint64_t* seeds = nullptr;         // device, per page
    std::vector<uint64_t> seeds_h;
    unsigned long long* sum = nullptr; // device
    cudaGraphExec_t g = nullptr;
};
constexpr int kSplit = 8;   // blocks per page

void fill(const Pool& p, Gather& G, int first, int count, uint64_t seed, cudaStream_t s) {
    fill_pages<<<g_sms * 16, 512, 0, s>>>((unsigned*)p.base(), G.page_bytes / 4, first, count, seed);
    CK(cudaGetLastError());
    for (int i = first; i < first + count; ++i) G.seeds_h[(size_t)i] = seed;
    CK(cudaMemcpyAsync(G.seeds, G.seeds_h.data(), G.seeds_h.size() * 8, cudaMemcpyHostToDevice, s));
}
Gather make_gather(const Pool& p, size_t page_bytes, cudaStream_t s) {
    Gather G;
    G.page_bytes = page_bytes;
    G.pages = (int)(p.bytes / page_bytes);
    std::vector<int> t((size_t)G.pages);
    std::iota(t.begin(), t.end(), 0);
    std::mt19937 rng(7);
    std::shuffle(t.begin(), t.end(), rng);
    CK(cudaMalloc(&G.table, t.size() * 4));
    CK(cudaMemcpy(G.table, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
    G.seeds_h.assign((size_t)G.pages, 0);
    CK(cudaMalloc(&G.seeds, (size_t)G.pages * 8));
    CK(cudaMalloc(&G.sum, 8));
    fill(p, G, 0, G.pages, 1, s);
    // the captured read: zero the sum, gather every page of the table
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    CK(cudaMemsetAsync(G.sum, 0, 8, s));
    gather_pages<<<dim3(kSplit, (unsigned)G.pages), 512, 0, s>>>((const uint4*)p.base(), G.table, page_bytes / 16, G.sum);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&G.g, g, 0));
    CK(cudaGraphDestroy(g));
    CK(cudaStreamSynchronize(s));
    return G;
}
void free_gather(Gather& G) {
    CK(cudaGraphExecDestroy(G.g));
    CK(cudaFree(G.table));
    CK(cudaFree(G.seeds));
    CK(cudaFree(G.sum));
    G = Gather{};
}
// true when the graph's sum is what the pattern says
bool check(Gather& G, cudaStream_t s) {
    CK(cudaGraphLaunch(G.g, s));
    unsigned long long got = 0, want = 0;
    CK(cudaMemcpyAsync(&got, G.sum, 8, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaMemsetAsync(G.sum, 0, 8, s));
    expect_pages<<<g_sms * 16, 512, 0, s>>>(G.table, G.pages, G.page_bytes / 4, G.seeds, G.sum);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(&want, G.sum, 8, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    return got == want;
}

int g_fail = 0;

void part_reads(double gib, size_t gran) {
    const size_t bytes = (size_t)(gib * 1073741824.0);
    const size_t page = 2990080;   // a kv8 KV page (src/kern/qsa/qsa.h kPageBytes8): pages straddle the chunks
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    struct Kind {
        const char* name;
        size_t chunk;
    };
    const Kind kinds[] = {{"cudaMalloc", 0}, {"vmm, one handle", 0}, {"vmm, 2 MiB handles", 2ull << 20},
                          {"vmm, 32 MiB handles", 32ull << 20}};
    for (const Kind& k : kinds) {
        size_t chunk = k.chunk;
        if (std::string(k.name) == "vmm, one handle") chunk = (bytes + gran - 1) / gran * gran;
        chunk = chunk ? std::max(chunk, gran) : 0;
        const double t0 = now_us();
        Pool p = make_pool(bytes, chunk);
        const double t1 = now_us();
        Gather G = make_gather(p, page, s);
        lab::Timing t = lab::time_gpu([&] { lab::raw_read_kernel<<<g_sms * 16, 512, 0, s>>>((const uint4*)p.base(), p.bytes / 16, g_scratch); }, 10, s);
        char name[96];
        std::snprintf(name, sizeof name, "stream %s", k.name);
        lab::report(name, (double)p.bytes, t);
        t = lab::time_gpu([&] { CK(cudaGraphLaunch(G.g, s)); }, 10, s);
        std::snprintf(name, sizeof name, "page gather (graph) %s", k.name);
        lab::report(name, (double)G.pages * page, t);
        // launch + wait of a tiny kernel's graph with this many handles mapped
        cudaGraph_t tg;
        cudaGraphExec_t tge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        tiny_kernel<<<1, 32, 0, s>>>(g_scratch);
        CK(cudaStreamEndCapture(s, &tg));
        CK(cudaGraphInstantiate(&tge, tg, 0));
        std::vector<double> lat;
        for (int i = 0; i < 300; ++i) {
            const double a = now_us();
            CK(cudaGraphLaunch(tge, s));
            CK(cudaStreamSynchronize(s));
            lat.push_back(now_us() - a);
        }
        std::sort(lat.begin(), lat.end());
        std::printf("RESULT %-44s | handles %zu, made in %.1f ms | tiny graph launch + wait: median %.1f us, p90 %.1f us\n",
                    ("handles " + std::string(k.name)).c_str(), p.va ? p.h.size() : 0, (t1 - t0) / 1e3, lat[lat.size() / 2],
                    lat[lat.size() * 9 / 10]);
        CK(cudaGraphExecDestroy(tge));
        CK(cudaGraphDestroy(tg));
        if (!check(G, s)) {
            std::printf("FAIL %s: the gather's sum is wrong\n", k.name);
            g_fail = 1;
        }

        if (p.va && p.chunk == (2ull << 20)) {
            // (a) chunks beside the graph: a host thread maps and unmaps 2 MiB chunks of another range as fast as it
            // can while the graph runs back to back; the graph's speed against the same without
            CUdeviceptr side = 0;
            const size_t side_bytes = 256ull << 20;
            DK(V->reserve(&side, side_bytes, 0, 0, 0));
            std::atomic<bool> stop{false};
            std::atomic<long> maps{0};
            lab::Timing quiet = lab::time_gpu([&] { CK(cudaGraphLaunch(G.g, s)); }, 20, s);
            std::thread th([&] {
                size_t o = 0;
                while (!stop.load()) {
                    CUmemGenericAllocationHandle h = map_chunk(side + o, 2ull << 20);
                    unmap_chunk(side + o, 2ull << 20, h);
                    o = (o + (2ull << 20)) % side_bytes;
                    maps.fetch_add(1);
                }
            });
            const double c0 = now_us();
            lab::Timing busy = lab::time_gpu([&] { CK(cudaGraphLaunch(G.g, s)); }, 20, s);
            const double c1 = now_us();
            stop = true;
            th.join();
            std::printf("RESULT %-44s | quiet best %.3f / median %.3f ms; with %.0f map + unmap pairs per second beside: "
                        "best %.3f / median %.3f ms (%+.2f %% median)\n",
                        "gather beside map + unmap churn", quiet.best_ms, quiet.median_ms, maps.load() / ((c1 - c0) / 1e6),
                        busy.best_ms, busy.median_ms, 100.0 * (busy.median_ms / quiet.median_ms - 1));
            DK(V->addr_free(side, side_bytes));
            if (!check(G, s)) {
                std::printf("FAIL churn: the gather's sum is wrong\n");
                g_fail = 1;
            }
            // (b) the captured graph after its own range changed: the second half of the chunks unmapped and released,
            // new physical memory mapped there, those pages written with another seed; the same graph, not
            // captured again, must read the new contents
            const size_t half = p.h.size() / 2;
            const double u0 = now_us();
            for (size_t i = half; i < p.h.size(); ++i) unmap_chunk(p.va + i * p.chunk, p.chunk, p.h[i]);
            const double u1 = now_us();
            for (size_t i = half; i < p.h.size(); ++i) p.h[i] = map_chunk(p.va + i * p.chunk, p.chunk);
            const double u2 = now_us();
            const int first = (int)(half * p.chunk / page);   // pages wholly or partly in the new half: written again
            fill(p, G, first, G.pages - first, 2, s);
            const bool ok = check(G, s);
            std::printf("RESULT %-44s | %zu chunks unmapped in %.1f ms, mapped again in %.1f ms; the old graph reads the "
                        "new memory: %s\n",
                        "graph after remap (no new capture)", p.h.size() - half, (u1 - u0) / 1e3, (u2 - u1) / 1e3,
                        ok ? "yes" : "NO");
            if (!ok) g_fail = 1;
        }
        free_gather(G);
        free_pool(p);
    }
    CK(cudaStreamDestroy(s));
}

}  // namespace

int main(int argc, char** argv) {
    const double gib = argc > 1 ? std::max(0.5, std::atof(argv[1])) : 2.0;
    CK(cudaSetDevice(0));
    CK(cudaFree(nullptr));
    CK(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaMalloc(&g_scratch, 256));
    Vmm v;
    V = &v;
    const size_t gran = part_info();
    {
        void* d = nullptr;   // the ceiling of this run
        CK(cudaMalloc(&d, 1ull << 30));
        CK(cudaMemset(d, 1, 1ull << 30));
        lab::raw_read(d, 1ull << 30, g_scratch);
        CK(cudaFree(d));
    }
    part_costs(gran);
    part_beside(gran);
    part_reads(gib, gran);
    std::printf("%s\n", g_fail ? "FAIL" : "PASS: every gather read what was written");
    return g_fail;
}
