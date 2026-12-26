#include "src/kern_compat/sm120/hc/common.cuh"
namespace fp4::hc {
size_t workspace_bytes() { return chunk_workspace_bytes(kMaxWindow); }
cudaError_t setup() { return detail::setup_chunk(); }
cudaError_t read_m1(const Read& r, cudaStream_t stream, bool pdl) { return read_chunk(r, kMaxRows, stream, pdl); }
cudaError_t read(const Read& r, cudaStream_t stream, bool pdl) { return read_chunk(r, kMaxRows, stream, pdl); }
cudaError_t read_window(const Read& r, int ncap, cudaStream_t stream, bool pdl) { return read_chunk(r, ncap, stream, pdl); }
cudaError_t window_kernel_launch(const Read& r, int ncap, cudaStream_t stream, bool pdl) { return read_chunk(r, ncap, stream, pdl); }
namespace detail {
size_t window_workspace_bytes() { return chunk_workspace_bytes(kMaxWindow); }
size_t window_timer_offset() { return 0; }
cudaError_t setup_window() { return cudaSuccess; }
}  // namespace detail
}  // namespace fp4::hc
