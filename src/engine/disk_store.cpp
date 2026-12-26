// disk_store.cpp - the disk store's file format and I/O (disk_store.h): headers, sums, reads through the loader's
// unbuffered read queue straight into host-tier blocks, unbuffered writes from them, the private folder.
#include "src/engine/disk_store.h"

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#include <sddl.h>
#else
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_acle.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <nmmintrin.h>
#endif
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <new>
#include <system_error>

#include "src/load/reader.h"

namespace fp4::engine {
namespace {

constexpr char kMagic[8] = {'N', 'B', 'K', 'V', 'D', 'I', 'S', 'K'};
constexpr size_t kAlign = 4096;
constexpr size_t kFixed = 36;                        // magic, version, header bytes, file bytes, header sum, used
constexpr uint64_t kHeaderMax = 256ull << 20;        // more is not a header of ours
constexpr uint32_t kInFlight = 16;                   // reads in flight (src/load/reader.h: 10-14 GB/s with 4 or more)
constexpr uint32_t kStageRead = 4u << 20;            // the Key16 region is read in pieces of this many bytes
constexpr size_t kWriteMax = 64u << 20;              // one write call at most (neighbouring blocks are merged)

size_t align_up(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

// The CRC instructions whatever -mcpu the build was given (both machines' cores have them); on the loop too, so GCC
// inlines the helper into it.
#ifdef _WIN32
#define FP4_CRC_TARGET
#elif defined(__aarch64__)
#define FP4_CRC_TARGET __attribute__((target("+crc")))
#elif defined(__x86_64__)
#define FP4_CRC_TARGET __attribute__((target("sse4.2")))
#else
#define FP4_CRC_TARGET
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
FP4_CRC_TARGET inline uint32_t crc8(uint32_t c, uint64_t v) { return __crc32cd(c, v); }
#elif defined(__x86_64__) || defined(_M_X64)
FP4_CRC_TARGET inline uint32_t crc8(uint32_t c, uint64_t v) { return static_cast<uint32_t>(_mm_crc32_u64(c, v)); }
#endif

// ------------------------------------------------------------------------------------------------ header bytes

class Out {
public:
    void u32(uint32_t v) { put(&v, 4); }
    void i32(int32_t v) { put(&v, 4); }
    void u64(uint64_t v) { put(&v, 8); }
    void str(std::string_view s) {
        u32(static_cast<uint32_t>(s.size()));
        put(s.data(), s.size());
    }
    void put(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        bytes.insert(bytes.end(), b, b + n);
    }
    std::vector<uint8_t> bytes;
};

class In {
public:
    In(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    bool u32(uint32_t* v) { return get(v, 4); }
    bool i32(int32_t* v) { return get(v, 4); }
    bool u64(uint64_t* v) { return get(v, 8); }
    bool str(std::string* s, size_t max) {
        uint32_t n = 0;
        if (!u32(&n) || n > max || n > n_ - at_) return false;
        s->assign(reinterpret_cast<const char*>(p_ + at_), n);
        at_ += n;
        return true;
    }
    bool get(void* v, size_t n) {
        if (n > n_ - at_) return false;
        std::memcpy(v, p_ + at_, n);
        at_ += n;
        return true;
    }

private:
    const uint8_t* p_;
    size_t n_, at_ = 0;
};

// ------------------------------------------------------------------------------------------------ files

#ifdef _WIN32
// A security descriptor with a protected DACL that lets the current user alone in (files, and the folder and what
// is made in it): conversations are what users wrote, so other accounts of the machine must not read them.
class PrivateSa {
public:
    PrivateSa() {
        HANDLE tok = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) return;
        DWORD n = 0;
        GetTokenInformation(tok, TokenUser, nullptr, 0, &n);
        std::vector<uint8_t> buf(n);
        LPWSTR sid = nullptr;
        if (n && GetTokenInformation(tok, TokenUser, buf.data(), n, &n) &&
            ConvertSidToStringSidW(reinterpret_cast<TOKEN_USER*>(buf.data())->User.Sid, &sid)) {
            const std::wstring sddl = std::wstring(L"D:P(A;OICI;FA;;;") + sid + L")";
            LocalFree(sid);
            if (ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &sd_, nullptr))
                sa_ = SECURITY_ATTRIBUTES{sizeof(SECURITY_ATTRIBUTES), sd_, FALSE};
        }
        CloseHandle(tok);
    }
    ~PrivateSa() {
        if (sd_) LocalFree(sd_);
    }
    SECURITY_ATTRIBUTES* get() { return sd_ ? &sa_ : nullptr; }

private:
    PSECURITY_DESCRIPTOR sd_ = nullptr;
    SECURITY_ATTRIBUTES sa_{};
};

PrivateSa& private_sa() {
    static PrivateSa sa;
    return sa;
}

bool make_private_dir(const std::filesystem::path& dir, std::string* error) {
    std::error_code ec;
    if (std::filesystem::is_directory(dir, ec)) return true;   // the user's own folder: its permissions stay
    if (dir.has_parent_path()) std::filesystem::create_directories(dir.parent_path(), ec);
    SECURITY_ATTRIBUTES* sa = private_sa().get();
    if (!sa) {
        *error = "cannot make a security descriptor for the current user";
        return false;
    }
    if (!CreateDirectoryW(dir.c_str(), sa) && GetLastError() != ERROR_ALREADY_EXISTS) {
        *error = std::format("cannot create {} ({})", dir.string(), GetLastError());
        return false;
    }
    return true;
}

// Unbuffered writes (the Windows file cache would hold gigabytes of dirty pages the lazy writer then flushes).
class OutFile {
public:
    ~OutFile() { close(); }
    bool open(const std::filesystem::path& p, std::string* error) {
        SECURITY_ATTRIBUTES* sa = private_sa().get();
        if (!sa) {
            *error = "cannot make a security descriptor for the current user";
            return false;
        }
        h_ = CreateFileW(p.c_str(), GENERIC_WRITE, 0, sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING,
                         nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            h_ = nullptr;
            *error = std::format("cannot create {} ({})", p.string(), GetLastError());
            return false;
        }
        return true;
    }
    bool write(uint64_t off, const void* p, size_t n, std::string* error) {
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(off);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        DWORD done = 0;
        if (!WriteFile(h_, p, static_cast<DWORD>(n), &done, &ov) || done != n) {
            *error = std::format("write of {} bytes at {} failed ({})", n, off, GetLastError());
            return false;
        }
        return true;
    }
    bool finish(std::string*) { return true; }
    void close() {
        if (h_) CloseHandle(h_), h_ = nullptr;
    }

private:
    HANDLE h_ = nullptr;
};

bool replace_file(const std::filesystem::path& from, const std::filesystem::path& to, std::string* error) {
    if (MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING)) return true;
    *error = std::format("cannot rename {} ({})", from.string(), GetLastError());
    return false;
}

std::FILE* open_read(const std::filesystem::path& p) { return _wfopen(p.c_str(), L"rb"); }
bool seek(std::FILE* f, uint64_t off) { return _fseeki64(f, static_cast<long long>(off), SEEK_SET) == 0; }
#else
bool make_private_dir(const std::filesystem::path& dir, std::string* error) {
    std::error_code ec;
    if (std::filesystem::is_directory(dir, ec)) return true;   // the user's own folder: its permissions stay
    if (dir.has_parent_path()) std::filesystem::create_directories(dir.parent_path(), ec);
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
        *error = std::format("cannot create {} ({})", dir.string(), std::strerror(errno));
        return false;
    }
    return true;
}

// O_DIRECT where the file system and the memory allow it (the DGX Spark's page cache comes out of the GPU's memory);
// else through the page cache, synced and dropped from it at the end. Mode 0600: the user alone.
class OutFile {
public:
    ~OutFile() { close(); }
    bool open(const std::filesystem::path& p, std::string* error) {
        fd_ = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_DIRECT, 0600);
        if (fd_ < 0 && errno == EINVAL) {
            fd_ = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
            direct_ = false;
        }
        if (fd_ < 0) {
            *error = std::format("cannot create {} ({})", p.string(), std::strerror(errno));
            return false;
        }
        return true;
    }
    bool write(uint64_t off, const void* p, size_t n, std::string* error) {
        const auto* b = static_cast<const uint8_t*>(p);
        while (n > 0) {
            const ssize_t got = ::pwrite(fd_, b, n, static_cast<off_t>(off));
            if (got < 0 && errno == EINTR) continue;
            if (got < 0 && direct_ && (errno == EINVAL || errno == EFAULT)) {   // pinned memory or the file system
                const int flags = ::fcntl(fd_, F_GETFL);
                if (flags >= 0) ::fcntl(fd_, F_SETFL, flags & ~O_DIRECT);
                direct_ = false;
                continue;
            }
            if (got <= 0) {
                *error = std::format("write of {} bytes at {} failed ({})", n, off, std::strerror(errno));
                return false;
            }
            b += got, off += static_cast<uint64_t>(got), n -= static_cast<size_t>(got);
        }
        return true;
    }
    bool finish(std::string* error) {
        if (direct_) return true;
        if (::fdatasync(fd_) != 0) {
            *error = std::format("fdatasync failed ({})", std::strerror(errno));
            return false;
        }
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        return true;
    }
    void close() {
        if (fd_ >= 0) ::close(fd_), fd_ = -1;
    }

private:
    int fd_ = -1;
    bool direct_ = true;
};

bool replace_file(const std::filesystem::path& from, const std::filesystem::path& to, std::string* error) {
    if (::rename(from.c_str(), to.c_str()) == 0) return true;
    *error = std::format("cannot rename {} ({})", from.string(), std::strerror(errno));
    return false;
}

std::FILE* open_read(const std::filesystem::path& p) { return std::fopen(p.c_str(), "rb"); }
bool seek(std::FILE* f, uint64_t off) { return ::fseeko(f, static_cast<off_t>(off), SEEK_SET) == 0; }
#endif

// A file's name when it is plain ASCII, as every name of ours, else empty: path::string() throws on Windows for a name
// the code page cannot hold, and the folder may hold anything of the user's.
std::string plain_name(const std::filesystem::path& p) {
    const std::filesystem::path f = p.filename();
    std::string s;
    for (const auto c : f.native()) {
        if (c <= 0 || c > 126) return {};
        s.push_back(static_cast<char>(c));
    }
    return s;
}

void delete_file(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

// The sum of a buffer of any length (zero-padded to 32 bytes).
uint64_t sum_any(const uint8_t* p, size_t n) {
    const size_t body = n & ~size_t{31};
    uint64_t h = body ? disk_sum(p, body) : 0;
    if (body < n) {
        uint8_t tail[32]{};
        std::memcpy(tail, p + body, n - body);
        h ^= disk_sum(tail, 32) * 0x9E3779B97F4A7C15ull;
    }
    return h ^ n;
}

}  // namespace

FP4_CRC_TARGET uint64_t disk_sum(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    uint32_t c0 = ~0u, c1 = ~0u, c2 = ~0u, c3 = ~0u;
    for (size_t i = 0; i + 32 <= n; i += 32) {
        uint64_t w[4];
        std::memcpy(w, b + i, 32);
        c0 = crc8(c0, w[0]), c1 = crc8(c1, w[1]), c2 = crc8(c2, w[2]), c3 = crc8(c3, w[3]);
    }
    const uint64_t lo = (static_cast<uint64_t>(c0) << 32) | c1, hi = (static_cast<uint64_t>(c2) << 32) | c3;
    return lo ^ (hi * 0x9E3779B97F4A7C15ull) ^ n;
}

std::string model_identity(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec))
        if (e.is_regular_file(ec) && (e.path().extension() == ".safetensors" || e.path().filename() == "config.json"))
            files.push_back(e.path());
    std::sort(files.begin(), files.end());
    std::string out;
    std::vector<uint8_t> buf;
    for (const auto& p : files) {
        const uint64_t size = std::filesystem::file_size(p, ec);
        std::FILE* f = open_read(p);
        uint64_t h = 0;
        if (f) {
            auto take = [&](uint64_t off, size_t n) {
                buf.assign(n, 0);
                if (n && seek(f, off) && std::fread(buf.data(), 1, n, f) == n) h = h * 31 + sum_any(buf.data(), n);
                else h = h * 31 + 1;
            };
            if (p.extension() == ".safetensors") {
                uint64_t hn = 0;
                if (size >= 8 && std::fread(&hn, 8, 1, f) == 1 && hn <= size - 8 && hn < (512ull << 20)) {
                    take(8, static_cast<size_t>(hn));
                    const uint64_t data = 8 + hn, sample = 64 << 10;
                    if (size > data + sample)
                        for (int k = 0; k < 4; ++k) take(data + (size - data - sample) / 3 * static_cast<uint64_t>(k), sample);
                }
            } else {
                take(0, static_cast<size_t>(std::min<uint64_t>(size, 1 << 20)));
            }
            std::fclose(f);
        }
        out += std::format("{} {} {:016x}; ", p.filename().string(), size, h);
    }
    return out;
}

std::string disk_name(std::string_view salt, std::span<const int32_t> tokens) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) {
        for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
    };
    mix(salt.data(), salt.size());
    const uint8_t sep = 0xff;
    mix(&sep, 1);
    mix(tokens.data(), tokens.size() * 4);
    return std::format("{:016x}.nkv", h);
}

DiskStore::~DiskStore() {
    if (stage_) ::operator delete(stage_, std::align_val_t{kAlign});
}

uint8_t* DiskStore::staging(size_t bytes) {
    if (bytes <= stage_bytes_) return stage_;
    if (stage_) ::operator delete(stage_, std::align_val_t{kAlign});
    stage_bytes_ = align_up(bytes);
    stage_ = static_cast<uint8_t*>(::operator new(stage_bytes_, std::align_val_t{kAlign}, std::nothrow));
    if (!stage_) stage_bytes_ = 0;
    return stage_;
}

uint64_t DiskStore::file_bytes(size_t tokens, size_t salt, int pages, int snaps) const {
    const size_t sb = (layout_.snap_bytes + layout_.page_b - 1) / layout_.page_b;
    const size_t head = kFixed + 4 + fingerprint_.size() + 24 + 4 + salt + 12 + 4 + tokens * 4 + 4 + 16 +
                        static_cast<size_t>(pages) * (layout_.k16_b ? 16 : 8) + 4 +
                        static_cast<size_t>(snaps) * (20 + 8 + 4 + sb * 8);
    return align_up(head) + static_cast<uint64_t>(pages) * layout_.page_b +
           align_up(static_cast<size_t>(pages) * layout_.k16_b) + static_cast<uint64_t>(snaps) * layout_.snap_bytes;
}

std::unique_ptr<DiskStore> DiskStore::open(const std::filesystem::path& dir, std::string fingerprint,
                                           const DiskLayout& layout, uint64_t cap, std::string* error) {
    std::unique_ptr<DiskStore> s(new DiskStore());
    s->dir_ = dir;
    s->fingerprint_ = std::move(fingerprint);
    s->layout_ = layout;
    s->cap_ = cap;
    if (layout.page_b == 0 || layout.page_b % kAlign || layout.snap_bytes % kAlign) {
        *error = "the host tier's blocks are not whole 4 KiB pages";
        return nullptr;
    }
    if (!make_private_dir(dir, error)) return nullptr;
    std::error_code ec;
    std::vector<std::filesystem::path> files;
    int dropped = 0, leftovers = 0;
    std::string why_first;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        const std::string name = plain_name(e.path());
        if (name.ends_with(".nkv.tmp")) {   // a write the last stop did not finish
            delete_file(e.path());
            ++leftovers;
        } else if (name.ends_with(".nkv")) {
            files.push_back(e.path());
        }
    }
    if (ec) {
        *error = std::format("cannot list {}: {}", dir.string(), ec.message());
        return nullptr;
    }
    for (const auto& p : files) {
        DiskConv c;
        std::string why;
        if (!s->read_header(p, &c, &why)) {
            delete_file(p);
            ++dropped;
            if (why_first.empty()) why_first = p.filename().string() + ": " + why;
            continue;
        }
        c.name = p.filename().string();
        s->convs_.push_back(std::move(c));
    }
    std::sort(s->convs_.begin(), s->convs_.end(), [](const DiskConv& a, const DiskConv& b) { return a.stamp > b.stamp; });
    uint64_t total = 0;
    for (const DiskConv& c : s->convs_) total += c.bytes;
    s->note_ = std::format("{} conversations ({:.2f} GB)", s->convs_.size(), total / 1e9);
    if (dropped) s->note_ += std::format(", {} files deleted (first: {})", dropped, why_first);
    if (leftovers) s->note_ += std::format(", {} unfinished writes deleted", leftovers);
    return s;
}

bool DiskStore::read_header(const std::filesystem::path& p, DiskConv* c, std::string* why) const {
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(p, ec);
    if (ec || size < kAlign) return *why = "short", false;
    std::FILE* f = open_read(p);
    if (!f) return *why = "cannot be opened", false;
    std::vector<uint8_t> h(kAlign);
    bool ok = std::fread(h.data(), 1, kAlign, f) == kAlign;
    uint32_t version = 0, head = 0, used = 0;
    uint64_t bytes = 0, sum = 0;
    if (ok) {
        std::memcpy(&version, h.data() + 8, 4), std::memcpy(&head, h.data() + 12, 4);
        std::memcpy(&bytes, h.data() + 16, 8), std::memcpy(&sum, h.data() + 24, 8), std::memcpy(&used, h.data() + 32, 4);
        ok = std::memcmp(h.data(), kMagic, 8) == 0;
        if (!ok) *why = "not a stored conversation";
    }
    if (ok && version != kDiskVersion) ok = false, *why = std::format("format {} (this server writes {})", version, kDiskVersion);
    if (ok && (head < kAlign || head % kAlign || head > kHeaderMax || used > head || used < kFixed))
        ok = false, *why = "damaged header";
    if (ok && bytes != size) ok = false, *why = std::format("{} bytes, the header says {}", size, bytes);
    if (ok && head > kAlign) {
        h.resize(head);
        ok = std::fread(h.data() + kAlign, 1, head - kAlign, f) == head - kAlign;
        if (!ok) *why = "short header";
    }
    std::fclose(f);
    if (!ok) return false;
    if (disk_sum(h.data() + 32, head - 32) != sum) return *why = "damaged header (sum)", false;
    In in(h.data() + kFixed, used - kFixed);
    std::string fp;
    uint64_t page_b = 0, k16_b = 0, snap_bytes = 0;
    if (!in.str(&fp, head) || fp != fingerprint_) return *why = "made by another model, side file, form or version", false;
    if (!in.u64(&page_b) || !in.u64(&k16_b) || !in.u64(&snap_bytes) || page_b != layout_.page_b ||
        k16_b != layout_.k16_b || snap_bytes != layout_.snap_bytes)
        return *why = "another block layout", false;
    uint32_t n = 0, pages = 0;
    int32_t prompt = 0;
    if (!in.str(&c->salt, head) || !in.i32(&prompt) || !in.u64(&c->stamp) || !in.u32(&n) || n > head / 4)
        return *why = "damaged header", false;
    c->prompt = prompt;
    c->tokens.resize(n);
    if (!in.get(c->tokens.data(), static_cast<size_t>(n) * 4) || !in.u32(&pages) || !in.u64(&c->pages_off) ||
        !in.u64(&c->k16_off) || pages > n / 256 + 1)
        return *why = "damaged header", false;
    c->pages = static_cast<int>(pages);
    c->page_sums.resize(pages);
    c->k16_sums.resize(k16_b ? pages : 0);
    if (!in.get(c->page_sums.data(), pages * 8ull) || !in.get(c->k16_sums.data(), c->k16_sums.size() * 8))
        return *why = "damaged header", false;
    uint32_t ns = 0;
    const size_t sb = (snap_bytes + page_b - 1) / page_b;
    if (!in.u32(&ns) || ns > 4096) return *why = "damaged header", false;
    uint64_t at = align_up(static_cast<size_t>(head)) + static_cast<uint64_t>(pages) * page_b;
    if (c->pages_off != head || c->k16_off != at) return *why = "damaged header (offsets)", false;
    at += align_up(static_cast<size_t>(pages) * k16_b);
    c->snaps.resize(ns);
    int last = 0;
    for (DiskSnap& s : c->snaps) {
        int32_t v[5];
        uint32_t m = 0;
        if (!in.get(v, sizeof v) || !in.u64(&s.off) || !in.u32(&m) || m != sb) return *why = "damaged header", false;
        s.sums.resize(m);
        if (!in.get(s.sums.data(), m * 8ull)) return *why = "damaged header", false;
        s.pos = v[0];
        s.info = SnapshotInfo{true, v[0], v[1], v[2], v[3], v[4]};
        if (s.off != at || s.pos <= last || s.pos > static_cast<int>(n) || (s.pos + 255) / 256 > c->pages)
            return *why = "damaged header (snapshots)", false;
        last = s.pos;
        at += snap_bytes;
    }
    if (at != size) return *why = "damaged header (size)", false;
    c->bytes = size;
    return true;
}

bool DiskStore::read(size_t ci, const Read& r, std::string* error) {
    const DiskConv& c = convs_[ci];
    const DiskLayout& L = layout_;
    struct Piece {
        uint64_t off;
        uint32_t bytes;
        uint8_t* at;
        uint64_t sum;
        bool check;
    };
    std::vector<Piece> pieces;
    if (r.pages > c.pages || r.page.size() < static_cast<size_t>(r.pages) || (L.k16_b && r.k16.size() < static_cast<size_t>(r.pages)))
        return *error = "disk store: read beyond the conversation", false;
    for (int i = 0; i < r.pages; ++i)
        pieces.push_back({c.pages_off + static_cast<uint64_t>(i) * L.page_b, static_cast<uint32_t>(L.page_b),
                          r.page[static_cast<size_t>(i)], c.page_sums[static_cast<size_t>(i)], true});
    for (size_t j = 0; j < r.snaps.size(); ++j) {
        const DiskSnap& s = c.snaps[static_cast<size_t>(r.snaps[j])];
        for (size_t k = 0; k < s.sums.size(); ++k) {
            const size_t off = k * L.page_b, len = std::min(L.page_b, L.snap_bytes - off);
            pieces.push_back({s.off + off, static_cast<uint32_t>(len), r.snap[j][k], s.sums[k], true});
        }
    }
    const size_t k16_bytes = align_up(static_cast<size_t>(r.pages) * L.k16_b);
    uint8_t* stage = L.k16_b && r.pages ? staging(k16_bytes) : nullptr;
    if (L.k16_b && r.pages && !stage) return *error = "disk store: no memory for the Key16 pages", false;
    for (size_t off = 0; stage && off < k16_bytes; off += kStageRead)
        pieces.push_back({c.k16_off + off, static_cast<uint32_t>(std::min<size_t>(kStageRead, k16_bytes - off)), stage + off, 0,
                          false});
    const std::filesystem::path path = dir_ / c.name;
    auto q = load::ReadQueue::open(std::span<const std::filesystem::path>(&path, 1), kInFlight);
    if (!q) return *error = q.error().message, false;
    std::vector<uint32_t> free_tags;
    for (uint32_t t = kInFlight; t-- > 0;) free_tags.push_back(t);
    std::vector<size_t> at_tag(kInFlight);
    size_t next = 0, done = 0;
    load::ReadQueue::Done got[kInFlight];
    while (done < pieces.size()) {
        while (next < pieces.size() && !free_tags.empty()) {
            const uint32_t t = free_tags.back();
            const Piece& p = pieces[next];
            if (auto s = (*q)->submit(0, p.off, p.bytes, p.at, t); !s) return *error = s.error().message, false;
            free_tags.pop_back();
            at_tag[t] = next++;
        }
        auto w = (*q)->wait(got);
        if (!w) return *error = w.error().message, false;
        for (size_t i = 0; i < *w; ++i) {
            const Piece& p = pieces[at_tag[got[i].tag]];
            free_tags.push_back(got[i].tag);
            ++done;
            if (got[i].error || got[i].bytes != p.bytes)
                return *error = std::format("{}: read at {} gave {} of {} bytes (error {})", c.name, p.off, got[i].bytes,
                                            p.bytes, got[i].error),
                       false;
            if (p.check && disk_sum(p.at, p.bytes) != p.sum)
                return *error = std::format("{}: the piece at {} is damaged (sum)", c.name, p.off), false;
        }
    }
    for (int i = 0; stage && i < r.pages; ++i) {
        const uint8_t* src = stage + static_cast<size_t>(i) * L.k16_b;
        if (disk_sum(src, L.k16_b) != c.k16_sums[static_cast<size_t>(i)])
            return *error = std::format("{}: the Key16 copy of page {} is damaged (sum)", c.name, i), false;
        std::memcpy(r.k16[static_cast<size_t>(i)], src, L.k16_b);
    }
    return true;
}

bool DiskStore::write(Write& w, std::string* error) {
    DiskConv& c = w.head;
    const DiskLayout& L = layout_;
    const size_t sb = (L.snap_bytes + L.page_b - 1) / L.page_b;
    if (w.page.size() != static_cast<size_t>(c.pages) || (L.k16_b && w.k16.size() != w.page.size()) ||
        w.snap.size() != c.snaps.size())
        return *error = "disk store: the pieces do not match the header", false;
    // the offsets first (the header's size depends only on counts), then the sums, then the header
    const uint64_t total = file_bytes(c.tokens.size(), c.salt.size(), c.pages, static_cast<int>(c.snaps.size()));
    const uint64_t head = total - static_cast<uint64_t>(c.pages) * L.page_b - align_up(static_cast<size_t>(c.pages) * L.k16_b) -
                          c.snaps.size() * L.snap_bytes;
    c.pages_off = head;
    c.k16_off = head + static_cast<uint64_t>(c.pages) * L.page_b;
    uint64_t at = c.k16_off + align_up(static_cast<size_t>(c.pages) * L.k16_b);
    for (DiskSnap& s : c.snaps) s.off = at, at += L.snap_bytes;
    c.bytes = total;
    struct Piece {
        uint64_t off;
        size_t bytes;
        const uint8_t* at;
    };
    std::vector<Piece> pieces;
    c.page_sums.resize(static_cast<size_t>(c.pages));
    for (int i = 0; i < c.pages; ++i) {
        c.page_sums[static_cast<size_t>(i)] = disk_sum(w.page[static_cast<size_t>(i)], L.page_b);
        pieces.push_back({c.pages_off + static_cast<uint64_t>(i) * L.page_b, L.page_b, w.page[static_cast<size_t>(i)]});
    }
    for (size_t j = 0; j < c.snaps.size(); ++j) {
        if (w.snap[j].size() != sb) return *error = "disk store: a snapshot's blocks do not match", false;
        c.snaps[j].sums.resize(sb);
        for (size_t k = 0; k < sb; ++k) {
            const size_t off = k * L.page_b, len = std::min(L.page_b, L.snap_bytes - off);
            c.snaps[j].sums[k] = disk_sum(w.snap[j][k], len);
            pieces.push_back({c.snaps[j].off + off, len, w.snap[j][k]});
        }
    }
    // Key16 pages and the header through the aligned staging buffer (their host addresses are not 4 KiB aligned)
    const size_t k16_bytes = align_up(static_cast<size_t>(c.pages) * L.k16_b);
    uint8_t* stage = staging(k16_bytes + static_cast<size_t>(head));
    if (!stage) return *error = "disk store: no memory for the header", false;
    c.k16_sums.resize(L.k16_b ? static_cast<size_t>(c.pages) : 0);
    uint8_t* k16 = stage + head;
    for (size_t i = 0; i < c.k16_sums.size(); ++i) {
        std::memcpy(k16 + i * L.k16_b, w.k16[i], L.k16_b);
        c.k16_sums[i] = disk_sum(k16 + i * L.k16_b, L.k16_b);
    }
    if (k16_bytes > c.pages * L.k16_b) std::memset(k16 + c.pages * L.k16_b, 0, k16_bytes - c.pages * L.k16_b);
    if (k16_bytes) pieces.push_back({c.k16_off, k16_bytes, k16});
    Out o;
    o.str(fingerprint_);
    o.u64(L.page_b), o.u64(L.k16_b), o.u64(L.snap_bytes);
    o.str(c.salt);
    o.i32(c.prompt);
    o.u64(c.stamp);
    o.u32(static_cast<uint32_t>(c.tokens.size()));
    o.put(c.tokens.data(), c.tokens.size() * 4);
    o.u32(static_cast<uint32_t>(c.pages));
    o.u64(c.pages_off), o.u64(c.k16_off);
    o.put(c.page_sums.data(), c.page_sums.size() * 8);
    o.put(c.k16_sums.data(), c.k16_sums.size() * 8);
    o.u32(static_cast<uint32_t>(c.snaps.size()));
    for (const DiskSnap& s : c.snaps) {
        const int32_t v[5] = {s.pos, s.info.prev1, s.info.prev2, s.info.rope_delta, s.info.media_end};
        o.put(v, sizeof v);
        o.u64(s.off);
        o.u32(static_cast<uint32_t>(s.sums.size()));
        o.put(s.sums.data(), s.sums.size() * 8);
    }
    if (kFixed + o.bytes.size() > head) return *error = "disk store: the header outgrew its room", false;
    std::memset(stage, 0, static_cast<size_t>(head));
    std::memcpy(stage, kMagic, 8);
    const uint32_t version = kDiskVersion, head32 = static_cast<uint32_t>(head),
                   used = static_cast<uint32_t>(kFixed + o.bytes.size());
    std::memcpy(stage + 8, &version, 4), std::memcpy(stage + 12, &head32, 4), std::memcpy(stage + 16, &total, 8);
    std::memcpy(stage + 32, &used, 4);
    std::memcpy(stage + kFixed, o.bytes.data(), o.bytes.size());
    const uint64_t hsum = disk_sum(stage + 32, static_cast<size_t>(head) - 32);
    std::memcpy(stage + 24, &hsum, 8);
    pieces.push_back({0, static_cast<size_t>(head), stage});
    std::sort(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) { return a.off < b.off; });
    const std::filesystem::path final_path = dir_ / c.name, tmp = dir_ / (c.name + ".tmp");
    OutFile f;
    if (!f.open(tmp, error)) return false;
    bool ok = true;
    for (size_t i = 0; ok && i < pieces.size();) {   // neighbours in the file and in memory go as one write
        size_t j = i + 1, n = pieces[i].bytes;
        while (j < pieces.size() && pieces[j].off == pieces[i].off + n && pieces[j].at == pieces[i].at + n &&
               n + pieces[j].bytes <= kWriteMax)
            n += pieces[j++].bytes;
        ok = f.write(pieces[i].off, pieces[i].at, n, error);
        i = j;
    }
    ok = ok && f.finish(error);
    f.close();
    if (!ok || !replace_file(tmp, final_path, error)) {
        delete_file(tmp);
        return false;
    }
    return true;
}

void DiskStore::remove(size_t c) {
    if (c >= convs_.size()) return;
    delete_file(dir_ / convs_[c].name);
    convs_.erase(convs_.begin() + static_cast<std::ptrdiff_t>(c));
}

uint64_t DiskStore::newest_stamp() const {
    uint64_t s = 0;
    for (const DiskConv& c : convs_) s = std::max(s, c.stamp);
    return s;
}

}  // namespace fp4::engine
