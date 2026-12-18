// intrin.h - Linux port: the MSVC Arm64 intrinsics the sources use, as GCC builtins (same instructions: rbit+clz,
// clz, prfm). On the include path on Linux only.
#pragma once
#include <cstdint>
inline unsigned _CountTrailingZeros64(uint64_t v) noexcept { return static_cast<unsigned>(__builtin_ctzll(v)); }
inline unsigned _CountTrailingZeros(uint32_t v) noexcept { return static_cast<unsigned>(__builtin_ctz(v)); }
inline unsigned _CountLeadingZeros64(uint64_t v) noexcept { return static_cast<unsigned>(__builtin_clzll(v)); }
inline unsigned _CountLeadingZeros(uint32_t v) noexcept { return static_cast<unsigned>(__builtin_clz(v)); }
inline void __prefetch(const void* p) noexcept { __builtin_prefetch(p); }
