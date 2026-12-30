// bpe.cpp - byte-pair merging of one piece (bpe.h): a piece that is a token is that token; otherwise start from single
// bytes and repeatedly join the adjacent pair whose joined bytes have the lowest id (the leftmost such pair if the same
// bytes occur twice) until no adjacent pair joins to a token.
#include "sdk/text/bpe.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>

#include "sdk/text/hash.h"

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace nibbler::text {

namespace {

constexpr uint32_t kNone = 0xFFFFFFFFu;   // "these bytes are not a token": above every id
constexpr size_t kShort = 64;             // pieces up to this many bytes merge on the stack, longer ones on a heap
constexpr uint32_t kArity = 4;            // children per heap node: 4 measured 1.3x to 2x faster than 2 on 1 MiB pieces

// Scratch for long pieces, kept per thread so that encoding allocates only when a piece is longer than any before.
struct LongScratch {
    std::vector<uint32_t> next, prev, pos;
    std::vector<uint64_t> heap;
};
thread_local LongScratch t_long;

// Pieces that are not one token cost a merge (about twenty table lookups); the same words come back again and again
// (identifiers in code, words in prose), so each thread keeps the last result per hash slot. Direct-mapped, fixed
// size, allocated on the thread's first merge. A thread may serve several vocabularies: each entry names its own.
constexpr size_t kCacheBytes = 32;   // longer pieces are not kept
constexpr size_t kCacheIds = 8;      // nor pieces of more tokens
constexpr size_t kCacheEntries = 8192;
struct CacheEntry {
    uint64_t hash;
    uint32_t vocabulary;             // 0: empty
    uint8_t len, count;
    int32_t ids[kCacheIds];
    uint8_t bytes[kCacheBytes];
};
thread_local std::unique_ptr<CacheEntry[]> t_cache;

uint32_t next_vocabulary() {
    static std::atomic<uint32_t> last{0};
    return ++last;
}

inline void prefetch(const void* p) {
#if defined(_MSC_VER) && defined(_M_X64)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(_MSC_VER)
    __prefetch(p);
#else
    __builtin_prefetch(p);
#endif
}

}  // namespace

bool BytePairs::build(const char* bytes, std::span<const uint32_t> offset, std::string* error) {
    vocabulary_ = 0;
    if (offset.size() < 2 || offset.size() - 1 > kMaxTokens) {
        *error = "a vocabulary of " + std::to_string(offset.empty() ? 0 : offset.size() - 1) + " tokens";
        return false;
    }
    const auto count = static_cast<uint32_t>(offset.size() - 1);
    const auto* blob = reinterpret_cast<const uint8_t*>(bytes);
    // open addressing at a load factor below one half; the hashes first, then the inserts with the slot of a later
    // token prefetched: the table is larger than the caches
    uint32_t size = 1;
    while (size < 2u * count) size <<= 1;
    const uint32_t mask = size - 1;
    std::vector<Slot> slots(size, Slot{0, 0});
    std::vector<uint64_t> hashes(count);
    size_t longest = 0;
    for (uint32_t id = 0; id < count; ++id) {
        const size_t n = offset[id + 1] - offset[id];
        if (n == 0) continue;   // an id without bytes is never found
        if (n > 255) {
            *error = "token " + std::to_string(id) + " has " + std::to_string(n) + " bytes, more than 255";
            return false;
        }
        longest = std::max(longest, n);
        hashes[id] = detail::hash_bytes(blob + offset[id], n);
    }
    constexpr uint32_t kAhead = 16;
    for (uint32_t id = 0; id < count; ++id) {
        if (id + kAhead < count) prefetch(&slots[static_cast<uint32_t>(hashes[id + kAhead] >> 32) & mask]);
        const uint8_t* b = blob + offset[id];
        const size_t n = offset[id + 1] - offset[id];
        if (n == 0) continue;
        const uint64_t h = hashes[id];
        const auto tag = static_cast<uint32_t>(h);
        for (uint32_t i = static_cast<uint32_t>(h >> 32) & mask;; i = (i + 1) & mask) {
            Slot& s = slots[i];
            if (s.info == 0) {
                s = {tag, id | static_cast<uint32_t>(n) << 24};
                break;
            }
            if (s.tag == tag && (s.info >> 24) == n && std::memcmp(blob + offset[s.info & 0xFFFFFF], b, n) == 0) {
                *error = "token " + std::to_string(id) + " repeats token " + std::to_string(s.info & 0xFFFFFF);
                return false;
            }
        }
    }
    blob_ = blob, offset_ = offset.data();
    slots_ = std::move(slots), slot_mask_ = mask, max_len_ = longest;
    for (int b = 0; b < 256; ++b) {
        const auto byte = static_cast<uint8_t>(b);
        byte_id_[b] = find(&byte, 1);
        if (byte_id_[b] < 0) {
            *error = "byte " + std::to_string(b) + " is not a token";
            return false;
        }
    }
    vocabulary_ = next_vocabulary();
    return true;
}

int32_t BytePairs::find(const uint8_t* p, size_t n) const { return lookup(p, n, detail::hash_bytes(p, n)); }

int32_t BytePairs::lookup(const uint8_t* p, size_t n, uint64_t h) const {
    const auto tag = static_cast<uint32_t>(h);
    for (uint32_t i = static_cast<uint32_t>(h >> 32) & slot_mask_;; i = (i + 1) & slot_mask_) {
        const Slot s = slots_[i];
        if (s.info == 0) return -1;
        if (s.tag == tag && (s.info >> 24) == n) {
            const uint32_t id = s.info & 0xFFFFFF;
            if (std::memcmp(blob_ + offset_[id], p, n) == 0) return static_cast<int32_t>(id);
        }
    }
}

void BytePairs::encode(const uint8_t* p, size_t n, std::vector<int32_t>& out) const {
    if (n == 0) return;
    if (n == 1) {
        out.push_back(byte_id_[p[0]]);
        return;
    }
    const uint64_t h = detail::hash_bytes(p, n);
    if (n <= max_len_) {
        const int32_t id = lookup(p, n, h);
        if (id >= 0) {
            out.push_back(id);
            return;
        }
    }
    if (n > kShort) return merge_long(p, n, out);
    if (n > kCacheBytes) return merge_short(p, n, out);
    if (!t_cache) t_cache = std::make_unique<CacheEntry[]>(kCacheEntries);
    CacheEntry& e = t_cache[(h >> 17) & (kCacheEntries - 1)];
    if (e.hash == h && e.vocabulary == vocabulary_ && e.len == n && std::memcmp(e.bytes, p, n) == 0) {
        out.insert(out.end(), e.ids, e.ids + e.count);
        return;
    }
    const size_t before = out.size();
    merge_short(p, n, out);
    const size_t count = out.size() - before;
    if (count <= kCacheIds) {
        e.hash = h;
        e.vocabulary = vocabulary_;
        e.len = static_cast<uint8_t>(n);
        e.count = static_cast<uint8_t>(count);
        std::memcpy(e.ids, out.data() + before, count * sizeof(int32_t));
        std::memcpy(e.bytes, p, n);
    }
}

// Parts as start offsets, the id of each adjacent pair cached, a linear scan for the lowest.
void BytePairs::merge_short(const uint8_t* p, size_t n, std::vector<int32_t>& out) const {
    uint32_t start[kShort + 1];  // start[i] = first byte of part i; start[count] = n
    uint32_t pair[kShort];       // pair[i] = rank of parts i and i + 1 joined, or kNone
    uint32_t part[kShort];       // part[i] = rank of part i
    const auto rank_of = [&](uint32_t a, uint32_t b) -> uint32_t {
        if (b - a > max_len_) return kNone;
        const int32_t r = find(p + a, b - a);
        return r < 0 ? kNone : static_cast<uint32_t>(r);
    };
    size_t count = n;
    for (size_t i = 0; i <= n; ++i) start[i] = static_cast<uint32_t>(i);
    for (size_t i = 0; i < n; ++i) part[i] = static_cast<uint32_t>(byte_id_[p[i]]);
    for (size_t i = 0; i + 1 < n; ++i) pair[i] = rank_of(start[i], start[i + 2]);
    while (count > 1) {
        uint32_t best = kNone;
        size_t at = 0;
        for (size_t i = 0; i + 1 < count; ++i) {
            if (pair[i] < best) {
                best = pair[i];
                at = i;
            }
        }
        if (best == kNone) break;
        // join parts at and at + 1
        part[at] = best;
        std::memmove(start + at + 1, start + at + 2, (count - at - 1) * sizeof(uint32_t));
        std::memmove(part + at + 1, part + at + 2, (count - at - 2) * sizeof(uint32_t));
        if (count >= at + 3) std::memmove(pair + at + 1, pair + at + 2, (count - at - 3) * sizeof(uint32_t));
        --count;
        if (at + 1 < count) pair[at] = rank_of(start[at], start[at + 2]);
        if (at > 0) pair[at - 1] = rank_of(start[at - 1], start[at + 1]);
    }
    for (size_t i = 0; i < count; ++i) out.push_back(static_cast<int32_t>(part[i]));
}

// The same rule in O(n log n) for long pieces (a run of 100,000 letters is one piece): parts in a linked list, the
// adjacent pairs in a min-heap ordered by (rank, start offset), which picks the same pair as the linear scan. Part i
// is the part that starts at byte i, so node index = start offset and ties go to the leftmost pair.
void BytePairs::merge_long(const uint8_t* p, size_t n, std::vector<int32_t>& out) const {
    if (n >= kNone) {  // offsets are 32-bit; a single piece of 4 GiB is cut (not reachable through the server)
        merge_long(p, kNone - 1, out);
        encode(p + (kNone - 1), n - (kNone - 1), out);
        return;
    }
    LongScratch& sc = t_long;
    sc.next.resize(n);
    sc.prev.resize(n);
    sc.heap.resize(n);
    sc.pos.resize(n);
    uint32_t* next = sc.next.data();
    uint32_t* prev = sc.prev.data();
    // heap entries are keys rank << 32 | node, so a comparison reads only the heap; rank kNone never enters it
    uint64_t* heap = sc.heap.data();
    uint32_t* pos = sc.pos.data();  // place of node i in the heap, kNone if not there
    const auto n32 = static_cast<uint32_t>(n);
    const auto end_of = [&](uint32_t i) { return next[i] == kNone ? n32 : next[i]; };
    const auto key_of = [&](uint32_t a) -> uint64_t {  // key of the pair (a, next[a]); kNone rank if none
        const uint32_t b = next[a];
        uint32_t r = kNone;
        if (b != kNone && end_of(b) - a <= max_len_) {
            const int32_t t = find(p + a, end_of(b) - a);
            if (t >= 0) r = static_cast<uint32_t>(t);
        }
        return static_cast<uint64_t>(r) << 32 | a;
    };
    uint32_t size = 0;
    const auto sift_up = [&](uint32_t at, uint64_t key) {
        while (at > 0) {
            const uint32_t up = (at - 1) / kArity;
            if (heap[up] <= key) break;
            heap[at] = heap[up];
            pos[static_cast<uint32_t>(heap[at])] = at;
            at = up;
        }
        heap[at] = key;
        pos[static_cast<uint32_t>(key)] = at;
    };
    const auto sift_down = [&](uint32_t at, uint64_t key) {
        for (;;) {
            const uint32_t first = kArity * at + 1;
            if (first >= size) break;
            const uint32_t last = std::min(first + kArity, size);
            uint32_t c = first;
            for (uint32_t k = first + 1; k < last; ++k)
                if (heap[k] < heap[c]) c = k;
            if (heap[c] >= key) break;
            heap[at] = heap[c];
            pos[static_cast<uint32_t>(heap[at])] = at;
            at = c;
        }
        heap[at] = key;
        pos[static_cast<uint32_t>(key)] = at;
    };
    // put a node's new key in place: move it, add it or drop it
    const auto set_key = [&](uint32_t node, uint64_t key) {
        const uint32_t at = pos[node];
        if ((key >> 32) == kNone) {
            if (at == kNone) return;
            pos[node] = kNone;
            const uint64_t last = heap[--size];
            if (at == size) return;
            if (last < heap[at]) sift_up(at, last);
            else sift_down(at, last);
        } else if (at == kNone) {
            sift_up(size++, key);
        } else if (key < heap[at]) {
            sift_up(at, key);
        } else {
            sift_down(at, key);
        }
    };

    for (uint32_t i = 0; i < n32; ++i) {
        next[i] = i + 1 < n32 ? i + 1 : kNone;
        prev[i] = i > 0 ? i - 1 : kNone;
        pos[i] = kNone;
    }
    for (uint32_t i = 0; i + 1 < n32; ++i) {
        const uint64_t key = key_of(i);
        if ((key >> 32) != kNone) heap[size++] = key;
    }
    for (uint32_t at = size / kArity + 1; at-- > 0;)
        if (at < size) sift_down(at, heap[at]);
    for (uint32_t at = 0; at < size; ++at) pos[static_cast<uint32_t>(heap[at])] = at;

    while (size > 0) {
        const auto i = static_cast<uint32_t>(heap[0]);
        const uint32_t j = next[i];
        // join i and j: j leaves the list and the heap; the pairs of i and of its left neighbour change
        set_key(j, static_cast<uint64_t>(kNone) << 32 | j);
        next[i] = next[j];
        if (next[j] != kNone) prev[next[j]] = i;
        set_key(i, key_of(i));
        if (prev[i] != kNone) set_key(prev[i], key_of(prev[i]));
    }
    for (uint32_t i = 0; i != kNone; i = next[i]) out.push_back(find(p + i, end_of(i) - i));

    // a very long piece must not pin its scratch for the life of the thread
    if (n > (1u << 20)) t_long = LongScratch{};
}

}  // namespace nibbler::text
