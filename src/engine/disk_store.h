// disk_store.h - the conversation cache's disk store (lever 70, src/engine README "Disk store"): at a clean stop the
// server writes the conversations its cache holds, one file each (tokens, snapshot entries, KV pages), and a later
// start reads them back through the host tier when a request matches one better than anything in memory. This file
// is the format and the file I/O; cache_disk.cpp moves the conversations between the cache and the files.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/engine/core.h"

namespace fp4::engine {

// The file format's version; a file of another is deleted at open.
inline constexpr uint32_t kDiskVersion = 1;

// The checksum of every piece of a file (and of the header): CRC32C in four interleaved lanes on the Arm CRC
// instructions, folded into 64 bits. Not a cryptographic hash: it finds a damaged or cut file. n: a multiple of 32.
uint64_t disk_sum(const void* p, size_t n);

// The identity of a folder of model files (the checkpoint, the drafter): per *.safetensors and config.json its name,
// its size, the sum of its safetensors header and of four 64 KiB samples of its data. A copy of the same files in
// another folder has the same identity; a re-quantised checkpoint with the same tensor names does not.
std::string model_identity(const std::filesystem::path& dir);

// The blocks a file is cut into, as the host tier has them (Core::host_block_bytes and friends).
struct DiskLayout {
    size_t page_b = 0;       // one KV page (a multiple of 4 KiB)
    size_t k16_b = 0;        // its Key16 copy (0: no Key16)
    size_t snap_bytes = 0;   // one snapshot entry (a multiple of 4 KiB), cut into page_b blocks
};

struct DiskSnap {
    int pos = 0;
    SnapshotInfo info;
    uint64_t off = 0;              // in the file
    std::vector<uint64_t> sums;    // one per page_b block of the entry
};

// What a file's header holds: the index entry of one stored conversation.
struct DiskConv {
    std::string name;              // the file's name: 16 hex digits of the salt's and the tokens' hash, ".nkv"
    std::string salt;              // its cache_salt
    std::vector<int32_t> tokens;   // the committed ids (the cache's keyed ids)
    int prompt = 0;                // its last request's prompt length (ConvCache::Conv::prompt)
    uint64_t stamp = 0;            // larger: used more recently
    int pages = 0;                 // KV pages, positions 0, 256, ..
    uint64_t pages_off = 0, k16_off = 0;
    std::vector<uint64_t> page_sums, k16_sums;
    std::vector<DiskSnap> snaps;   // ascending
    uint64_t bytes = 0;            // the file's size
};

// The name a conversation is stored under (DiskConv::name).
std::string disk_name(std::string_view salt, std::span<const int32_t> tokens);

class DiskStore {
public:
    // Opens `dir`, creating it readable by the current user only (Windows: a protected DACL with that user alone;
    // Linux: mode 0700), and reads every *.nkv file's header (not its data). A file of another fingerprint, version
    // or layout, a short or damaged one, or one that cannot be read is deleted, as are leftovers of an interrupted
    // write. cap: the bytes the store may hold (the stop writes the newest conversations that fit). Null and *error
    // when the folder cannot be made or listed.
    static std::unique_ptr<DiskStore> open(const std::filesystem::path& dir, std::string fingerprint,
                                           const DiskLayout& layout, uint64_t cap, std::string* error);
    ~DiskStore();

    const std::vector<DiskConv>& convs() const { return convs_; }
    const DiskLayout& layout() const { return layout_; }
    uint64_t cap() const { return cap_; }
    const std::filesystem::path& dir() const { return dir_; }
    // What open() found: kept files, deleted files and why (one line).
    const std::string& note() const { return note_; }

    // The file of a conversation of `pages` pages and `snaps` snapshot entries, in bytes (header included).
    uint64_t file_bytes(size_t tokens, size_t salt, int pages, int snaps) const;

    // Reads conversation c's pages 0..pages-1 (page[i], and k16[i] with Key16) and the snapshot entries `snaps` (its
    // indices; snap[j] = the entry's block addresses) into host memory, checking every piece's sum. page and snap
    // addresses: 4 KiB aligned. False and *error on a short or failed read or a wrong sum (the caller deletes it).
    struct Read {
        int pages = 0;
        std::vector<uint8_t*> page, k16;
        std::vector<int> snaps;
        std::vector<std::vector<uint8_t*>> snap;
    };
    bool read(size_t c, const Read& r, std::string* error);

    // Writes one conversation: `head` gives name, salt, tokens, prompt, stamp, pages and the snapshots' pos and info;
    // page[i] (and k16[i]) the pages, snap[j] each entry's blocks. The sums, offsets and size are filled in. Written
    // to <name>.tmp and renamed over <name>, so a stop cut short leaves no damaged file under a stored name.
    struct Write {
        DiskConv head;
        std::vector<const uint8_t*> page, k16;
        std::vector<std::vector<const uint8_t*>> snap;
    };
    bool write(Write& w, std::string* error);

    // Deletes conversation c's file and forgets it.
    void remove(size_t c);
    // The newest stamp of any file (the stop numbers what it writes above it).
    uint64_t newest_stamp() const;

private:
    DiskStore() = default;
    bool read_header(const std::filesystem::path& p, DiskConv* out, std::string* why) const;
    uint8_t* staging(size_t bytes);

    std::filesystem::path dir_;
    std::string fingerprint_;
    DiskLayout layout_;
    uint64_t cap_ = 0;
    std::vector<DiskConv> convs_;
    std::string note_;
    uint8_t* stage_ = nullptr;     // 4 KiB aligned: the Key16 region and the header pass through it
    size_t stage_bytes_ = 0;
};

}  // namespace fp4::engine
