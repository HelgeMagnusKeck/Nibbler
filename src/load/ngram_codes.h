// ngram_codes.h - the PLE n-gram table in 5 or 4 bits (server --ngram-bits; src/load/README "The n-gram table in 5 or 4
// bits"): the values of its codes and the search tables of the conversion kernel (convert.cu). Plain types only, for
// host and CUDA.
//
// A row of 128 E4M3 values becomes 84 (5 bits) or 72 bytes (4 bits):
//   s[4]    5 bits: one scale byte per 32 values;  s[8]  4 bits: one per 16
//   c[64]   the low 4 bits of the codes, value i in byte i / 2 (even i: low nibble)
//   h[16]   5 bits only: the fifth bits, value i in bit i % 8 of byte i / 8
// Scale byte: bits 0-5 k, bit 6 the sign, bit 7 the set. k stands for a scale of 60 * 2^(-k/16); each of the two sets
// has 32 or 16 code values for each of the 16 phases k % 16, halved k / 16 times. They are written out per phase because
// an E4M3 value has only 8 steps to the octave: which of them the codes hit exactly depends on the phase. The values are
// denser near 0 and not symmetric: the longer side of a block takes the longer side of the codes through the sign.
#pragma once

#include <cstdint>

namespace fp4::load {

inline constexpr uint64_t kNgramRowBytes = 128;   // as stored
constexpr uint64_t ngram_scale_bytes(int bits) { return bits == 5 ? 4 : 8; }   // of a row
constexpr uint64_t ngram_code_row_bytes(int bits) { return ngram_scale_bytes(bits) + 16 * static_cast<uint64_t>(bits); }
inline constexpr int kNgramScales = 64;   // k
inline constexpr int kNgramTries = 16;    // k tried per block, set and sign (all but 0.3 % of the best ones)

// For the conversion: the squared error of every E4M3 byte under every k, for set 0, set 0 negated, set 1, set 1
// negated (one load for the four); the nearest code of the byte in each set (negated: byte b stands for b ^ 0x80); and
// per largest magnitude of a block (its E4M3 bits 0-6) the first k tried.
struct NgramSearch {
    alignas(16) float err[kNgramScales][256][4];
    uint8_t code[2][kNgramScales][256];
    uint8_t first[128];
};
void ngram_search(int bits, NgramSearch* out);

// What a scale byte and a code stand for, in units of the table's weight_scale.
double ngram_code_value(int bits, int scale_byte, int code);

// The BF16 value of every scale byte and code, out[scale byte << bits | code], of a table converted from FP8 with
// `weight_scale` (ple::Gather::values): 256 << bits values.
void ngram_code_values(int bits, float weight_scale, uint16_t* out);

}  // namespace fp4::load
