// wrong.cpp - kernel files the server must refuse with a sentence, one per WRONG_... define.
#include "sdk/api/kernel.h"

#if defined(WRONG_VERSION)      // made with another version of the interface
extern "C" NIB_EXPORT const NibKernel* nibbler_kernel(void);
extern "C" NIB_EXPORT const NibKernel* nibbler_kernel(void) {
    static NibKernel k{};
    k.size = sizeof k, k.api = NIB_API + 1, k.name = {"later", 5};
    return &k;
}
#elif defined(WRONG_INCOMPLETE)   // a table without its functions
extern "C" NIB_EXPORT const NibKernel* nibbler_kernel(void);
extern "C" NIB_EXPORT const NibKernel* nibbler_kernel(void) {
    static NibKernel k{};
    k.size = sizeof k, k.api = NIB_API, k.name = {"empty", 5};
    return &k;
}
#else                             // a library that is no kernel
extern "C" NIB_EXPORT int something_else(void);
extern "C" NIB_EXPORT int something_else(void) { return 1; }
#endif
