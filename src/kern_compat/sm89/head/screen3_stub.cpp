#include "src/kern/head/head2.h"

namespace fp4::kern {

cudaError_t head2_screen3_build(const void*, void*, cudaStream_t, ProdMatrix*) {
    return cudaErrorNotSupported;
}

}  // namespace fp4::kern
