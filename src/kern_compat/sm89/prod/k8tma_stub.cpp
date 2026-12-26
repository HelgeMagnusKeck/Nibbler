#include "src/kern/prod/k8.h"
namespace fp4::kern {
void prod8g_tma_select(int) {}
bool prod8g_tma_enabled() { return false; }
bool prod8g_tma_ok(const K8Matrix&, int, const int8_t*, int, const float*) { return false; }
cudaError_t prod8g_tma_rows(const K8Matrix&, const int8_t*, int, const float*, float*, int, int, const int*, cudaStream_t, bool) {
    return cudaErrorNotSupported;
}
}  // namespace fp4::kern
