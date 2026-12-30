// chain.cu - the kernels of nvidia_tests: a chain in which each kernel lets the next one start early, waits for the one
// before and folds its value into its own, so that a lost dependency shows as a wrong value; and the one that says a
// round is over.
#include "sdk/nvidia/kernels.cuh"

namespace nibbler::test {

namespace {

__global__ void link(uint32_t* values, int k, const uint32_t* step) {
    gpu::pdl_trigger();
    gpu::pdl_wait();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint32_t before = k == 0 ? *step : values[k - 1];
        values[k] = before * 2654435761u + static_cast<uint32_t>(k);
    }
}

__global__ void done(uint32_t* word, uint32_t value) {
    gpu::pdl_wait();
    gpu::signal_done(word, value);
}

}  // namespace

cudaError_t enqueue_chain(uint32_t* values, int kernels, const uint32_t* step, cudaStream_t stream) {
    for (int k = 0; k < kernels; ++k)
        if (cudaError_t e = gpu::launch_pdl(link, dim3(48), dim3(128), 0, stream, values, k, step); e != cudaSuccess)
            return e;
    return cudaSuccess;
}

cudaError_t enqueue_done(uint32_t* word, uint32_t value, cudaStream_t stream) {
    return gpu::launch_pdl(done, dim3(1), dim3(1), 0, stream, word, value);
}

}  // namespace nibbler::test
