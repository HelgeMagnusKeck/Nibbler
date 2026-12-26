#pragma once
#include <cstdint>
#include "src/kern/moe/moe.h"
namespace a8 {
constexpr int kXRow = kMoeHidden;
constexpr int kXScale = kMoeHidden / 32;
constexpr int kHRow = kMoeInner;
constexpr int kHScale = kMoeInner / 32;
constexpr int kA4X = moe_a4_row_bytes(kMoeHidden);
constexpr int kA4H = moe_a4_row_bytes(kMoeInner);
constexpr int kBN = 32;
__device__ __forceinline__ void quant_x8(const uint32_t*, size_t, int, uint8_t*, uint8_t*) {}
}  // namespace a8
