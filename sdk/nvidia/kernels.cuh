// kernels.cuh - device-side helpers for .cu files: programmatic dependent launch, the GPU's nanosecond clock, the store
// that ends a round, and a host template that launches a kernel with that launch form. A kernel launched so may start
// while the one before it still runs: it calls pdl_trigger() first, does everything that does not depend on the other
// kernel's output, and calls pdl_wait() before it reads that. Launched without the attribute both do nothing, so one
// kernel serves both forms.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <utility>

namespace nibbler::gpu {

// Waits until the previous kernel in the stream has finished and its writes are visible.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Lets the next kernel in the stream start its blocks (they still wait in their own pdl_wait()).
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// Nanoseconds of the GPU's global timer (the same clock for every SM).
__device__ __forceinline__ uint64_t globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Makes every earlier write of this thread visible to the host, then publishes `seq` in a mapped word. Called by
// one thread of the last kernel of a round, after all its other writes.
__device__ __forceinline__ void signal_done(uint32_t* word, uint32_t seq) {
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(word) = seq;
}

// Launches `kernel` on `stream` with programmatic stream serialization, so that inside a captured graph it may
// start while the previous kernel is still running (it must pdl_wait() before reading that kernel's output).
template <class... P, class... A>
cudaError_t launch_pdl(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, A&&... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem;
    config.stream = stream;
    config.attrs = attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, std::forward<A>(args)...);
}

}  // namespace nibbler::gpu
