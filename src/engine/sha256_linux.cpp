// sha256_linux.cpp - SHA-256 (FIPS 180-4) on the Arm SHA2 instructions, and the checksum of a file read with plain
// read() in 4 MiB pieces. The instructions do four rounds per call: sha256h / sha256h2 advance the two state halves,
// sha256su0 / sha256su1 make the next four words of the message schedule.
#include "src/engine/sha256_linux.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cerrno>
#include <cstring>
#include <memory>

#include <fcntl.h>
#include <unistd.h>

namespace fp4::engine {

namespace {

alignas(16) constexpr uint32_t kRound[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

// `blocks` whole 64-byte blocks into the state. The target attribute makes the instructions available whatever
// -mcpu the build was given; both machines' cores have them.
#if defined(__aarch64__)
__attribute__((target("+sha2"))) void compress(uint32_t state[8], const uint8_t* p, size_t blocks) noexcept {
    uint32x4_t abcd = vld1q_u32(state), efgh = vld1q_u32(state + 4);
    for (; blocks > 0; --blocks, p += 64) {
        const uint32x4_t abcd0 = abcd, efgh0 = efgh;
        // the block's sixteen big-endian words
        uint32x4_t w[4];
        for (int i = 0; i < 4; ++i) w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i)));
        for (int g = 0; g < 16; ++g) {   // four rounds each
            const uint32x4_t wk = vaddq_u32(w[g & 3], vld1q_u32(kRound + 4 * g));
            const uint32x4_t before = abcd;
            abcd = vsha256hq_u32(abcd, efgh, wk);
            efgh = vsha256h2q_u32(efgh, before, wk);
            // the words sixteen rounds on take this group's place: w[g & 3] is then the oldest of the four
            if (g < 12)
                w[g & 3] = vsha256su1q_u32(vsha256su0q_u32(w[g & 3], w[(g + 1) & 3]), w[(g + 2) & 3], w[(g + 3) & 3]);
        }
        abcd = vaddq_u32(abcd, abcd0);
        efgh = vaddq_u32(efgh, efgh0);
    }
    vst1q_u32(state, abcd);
    vst1q_u32(state + 4, efgh);
}
#else
inline uint32_t rotr32(uint32_t x, int n) noexcept { return (x >> n) | (x << (32 - n)); }
void compress(uint32_t state[8], const uint8_t* p, size_t blocks) noexcept {
    for (; blocks > 0; --blocks, p += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
                   (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)) + ((e & f) ^ (~e & g)) + kRound[i] + w[i];
            const uint32_t t2 = (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}
#endif

}  // namespace

void Sha256::update(const void* data, size_t bytes) noexcept {
    if (bytes == 0) return;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t held = static_cast<size_t>(bytes_ % 64);
    bytes_ += bytes;
    if (held) {   // fill the open block first
        const size_t take = bytes < 64 - held ? bytes : 64 - held;
        std::memcpy(block_ + held, p, take);
        held += take, p += take, bytes -= take;
        if (held < 64) return;
        compress(state_, block_, 1);
    }
    compress(state_, p, bytes / 64);
    std::memcpy(block_, p + (bytes & ~size_t{63}), bytes % 64);
}

void Sha256::finish(uint8_t digest[32]) noexcept {
    // the padding: a 1 bit, zeros, then the length in bits as 64 big-endian bits at a block's end
    const uint64_t bits = bytes_ * 8;
    size_t held = static_cast<size_t>(bytes_ % 64);
    block_[held++] = 0x80;
    if (held > 56) {
        std::memset(block_ + held, 0, 64 - held);
        compress(state_, block_, 1);
        held = 0;
    }
    std::memset(block_ + held, 0, 56 - held);
    for (int i = 0; i < 8; ++i) block_[56 + i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    compress(state_, block_, 1);
    for (int i = 0; i < 8; ++i)
        for (int b = 0; b < 4; ++b) digest[4 * i + b] = static_cast<uint8_t>(state_[i] >> (24 - 8 * b));
}

std::string sha256_hex(const uint8_t digest[32]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) s[2 * i] = kHex[digest[i] >> 4], s[2 * i + 1] = kHex[digest[i] & 15];
    return s;
}

std::string sha256_file_hex(const std::filesystem::path& p) {
    const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return {};
    // One pass from the start to the end: the kernel may read far ahead. That is all FADV_SEQUENTIAL does; it drops
    // nothing, and the file stays in the page cache. It is wanted there: the engine reads the side file's matrices
    // after the hash (core.cpp w4_side) from the cache, and drops the file from it when it closes it.
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    constexpr size_t kPiece = 4u << 20;
    const std::unique_ptr<uint8_t[]> buf(new uint8_t[kPiece]);
    Sha256 h;
    bool ok = true;
    for (;;) {
        const ssize_t n = read(fd, buf.get(), kPiece);
        if (n > 0) {
            h.update(buf.get(), static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            ok = false;
            break;
        }
    }
    close(fd);
    if (!ok) return {};
    uint8_t d[32];
    h.finish(d);
    return sha256_hex(d);
}

}  // namespace fp4::engine
