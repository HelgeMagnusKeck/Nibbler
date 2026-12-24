// vmm.cpp - VirtualRange (vmm.h): a reserved device address range, mapped chunk by chunk through the driver's virtual
// memory calls, which the runtime hands out (cudaGetDriverEntryPointByVersion): the engine stays a runtime-only binary.
#include "src/gpu/vmm.h"

#include "src/gpu/gpu.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <type_traits>

namespace fp4::gpu {

namespace {

struct Driver {
    decltype(&::cuMemCreate) create = nullptr;
    decltype(&::cuMemAddressReserve) reserve = nullptr;
    decltype(&::cuMemMap) map = nullptr;
    decltype(&::cuMemSetAccess) access = nullptr;
    decltype(&::cuMemGetAllocationGranularity) gran = nullptr;
    decltype(&::cuMemUnmap) unmap = nullptr;
    decltype(&::cuMemRelease) release = nullptr;
    decltype(&::cuMemAddressFree) addr_free = nullptr;
    decltype(&::cuDeviceGetAttribute) attr = nullptr;
    bool ok = false;
};

const Driver& driver() {
    static const Driver d = [] {
        Driver v;
        auto get = [](const char* name, auto& fn) {
            void* p = nullptr;
            cudaDriverEntryPointQueryResult q{};
            if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p)
                fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
            return fn != nullptr;
        };
        v.ok = get("cuMemCreate", v.create) && get("cuMemAddressReserve", v.reserve) && get("cuMemMap", v.map) &&
               get("cuMemSetAccess", v.access) && get("cuMemGetAllocationGranularity", v.gran) &&
               get("cuMemUnmap", v.unmap) && get("cuMemRelease", v.release) && get("cuMemAddressFree", v.addr_free) &&
               get("cuDeviceGetAttribute", v.attr);
        return v;
    }();
    return d;
}

CUmemAllocationProp device_prop() {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = 0;
    return p;
}

// "out of memory" in the text when the driver says so: the engine's start retry and the cache read that phrase
std::unexpected<Error> drv_fail(const char* call, CUresult r) {
    return fail("{}: {} (driver code {})", call, r == CUDA_ERROR_OUT_OF_MEMORY ? "out of memory" : "failed", static_cast<int>(r));
}

}  // namespace

Result<size_t> VirtualRange::granularity() {
    const Driver& d = driver();
    if (!d.ok) return fail("the CUDA driver has no virtual memory management calls");
    int vmm = 0;
    if (CUresult r = d.attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, 0); r != CUDA_SUCCESS)
        return drv_fail("cuDeviceGetAttribute", r);
    if (!vmm) return fail("the GPU's driver does not support virtual memory management");
    const CUmemAllocationProp prop = device_prop();
    size_t g = 0;
    if (CUresult r = d.gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM); r != CUDA_SUCCESS)
        return drv_fail("cuMemGetAllocationGranularity", r);
    return g;
}

Result<std::unique_ptr<VirtualRange>> VirtualRange::reserve(size_t bytes, size_t chunk) {
    auto g = granularity();
    if (!g) return std::unexpected(g.error());
    if (chunk == 0 || chunk % *g) return fail("chunks of {} bytes are no multiple of the granularity {}", chunk, *g);
    const size_t n = (bytes + chunk - 1) / chunk;
    CUdeviceptr va = 0;
    if (CUresult r = driver().reserve(&va, n * chunk, 0, 0, 0); r != CUDA_SUCCESS) return drv_fail("cuMemAddressReserve", r);
    std::unique_ptr<VirtualRange> v(new VirtualRange());
    v->base_ = reinterpret_cast<uint8_t*>(va);
    v->chunk_ = chunk;
    v->handles_.assign(n, 0);
    return v;
}

VirtualRange::~VirtualRange() {
    if (!base_) return;
    for (size_t c = 0; c < handles_.size(); ++c) (void)unmap(c);
    (void)driver().addr_free(reinterpret_cast<CUdeviceptr>(base_), handles_.size() * chunk_);
}

Result<void> VirtualRange::map(size_t c) {
    if (c >= handles_.size()) return fail("chunk {} of {}", c, handles_.size());
    if (handles_[c]) return {};
    const Driver& d = driver();
    const CUmemAllocationProp prop = device_prop();
    const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(base_) + c * chunk_;
    CUmemGenericAllocationHandle h = 0;
    if (CUresult r = d.create(&h, chunk_, &prop, 0); r != CUDA_SUCCESS) return drv_fail("cuMemCreate", r);
    if (CUresult r = d.map(va, chunk_, 0, h, 0); r != CUDA_SUCCESS) {
        (void)d.release(h);
        return drv_fail("cuMemMap", r);
    }
    CUmemAccessDesc a{};
    a.location = prop.location;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (CUresult r = d.access(va, chunk_, &a, 1); r != CUDA_SUCCESS) {
        (void)d.unmap(va, chunk_);
        (void)d.release(h);
        return drv_fail("cuMemSetAccess", r);
    }
    handles_[c] = h;
    ++mapped_;
    note_held(static_cast<int64_t>(chunk_), 0);   // GET /health's "memory" counts the mapped chunks (gpu.h held)
    return {};
}

Result<void> VirtualRange::unmap(size_t c) {
    if (c >= handles_.size() || !handles_[c]) return {};
    const Driver& d = driver();
    const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(base_) + c * chunk_;
    if (CUresult r = d.unmap(va, chunk_); r != CUDA_SUCCESS) return drv_fail("cuMemUnmap", r);
    const CUresult r = d.release(handles_[c]);   // the memory goes once it is unmapped and released
    handles_[c] = 0;
    --mapped_;
    note_held(-static_cast<int64_t>(chunk_), 0);
    if (r != CUDA_SUCCESS) return drv_fail("cuMemRelease", r);
    return {};
}

}  // namespace fp4::gpu
