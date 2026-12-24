// cache_disk.cpp - the conversation cache's disk store (lever 70, README "Disk store"): at the stop the idle
// conversations of both tiers go to files through the host tier's blocks; after a restart a request that a stored
// conversation restarts best reads it into the host tier, from where prepare() copies it to the GPU as any other.
#include "src/engine/cache.h"

#include "src/engine/disk_store.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>
#include <set>

namespace fp4::engine {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

int common_prefix(std::span<const int32_t> a, std::span<const int32_t> b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int>(i);
}

}  // namespace

// Ranked as find() ranks the tiers: the latest snapshot at or below the common prefix (and the limit); a snapshot at
// or beyond this engine's context cannot be resumed here (the file stays for an engine with more).
int ConvCache::disk_restart(std::span<const int32_t> ids, int limit, std::string_view salt, int* which) const {
    int best = 0;
    if (which) *which = -1;
    const std::vector<DiskConv>& convs = disk_->convs();
    for (size_t i = 0; i < convs.size(); ++i) {
        const DiskConv& d = convs[i];
        if (d.salt != salt) continue;
        const int upto = std::min(common_prefix(ids, d.tokens), limit);
        for (const DiskSnap& s : d.snaps)
            if (s.pos <= upto && s.pos < core_.max_context() && s.pos > best) {
                best = s.pos;
                if (which) *which = static_cast<int>(i);
            }
    }
    return best;
}

// The pages below the restart point and the snapshots up to it, as a restore from the host tier would copy them
// back; the whole file when that is all of it (the file then goes: the conversation lives in memory again and the
// stop writes it anew), else a part, and the file stays for other prompts. A damaged file is deleted and the prompt
// read as usual.
bool ConvCache::disk_take(std::span<const int32_t> ids, int limit, std::string_view salt, int floor, int* hb, int* hpos,
                          std::string* error) {
    if (!host_on_ || disk_->convs().empty()) return true;
    int di = -1;
    const int pos = disk_restart(ids, limit, salt, &di);
    if (di < 0 || pos <= floor) return true;
    const auto t0 = Clock::now();
    const DiskConv& d = disk_->convs()[static_cast<size_t>(di)];
    const int np = (pos + 255) / 256;
    std::vector<int> which;
    for (size_t j = 0; j < d.snaps.size(); ++j)
        if (d.snaps[j].pos <= pos) which.push_back(static_cast<int>(j));
    const int sb = core_.host_snapshot_blocks();
    const int n = np + static_cast<int>(which.size()) * sb;
    if (n > core_.host_blocks()) return true;   // more than the whole tier holds: read as usual
    if (!wait_copies(error)) return false;      // no copy may still run into the blocks host_alloc hands out
    std::vector<int> blocks = host_alloc(n);
    if (*hb >= 0 && !host_[static_cast<size_t>(*hb)].used) *hb = -1, *hpos = 0;   // host_alloc let it go (LRU)
    if (blocks.empty()) return true;
    DiskStore::Read r;
    r.pages = np;
    HostConv h;
    h.used = true;
    size_t at = 0;
    for (const int j : which) {   // the snapshots' blocks first, as evict_host lays them out
        HostSnap s{d.snaps[static_cast<size_t>(j)].pos, d.snaps[static_cast<size_t>(j)].info,
                   std::vector<int>(blocks.begin() + static_cast<std::ptrdiff_t>(at),
                                    blocks.begin() + static_cast<std::ptrdiff_t>(at + static_cast<size_t>(sb)))};
        at += static_cast<size_t>(sb);
        r.snaps.push_back(j);
        r.snap.emplace_back();
        for (const int b : s.blocks) r.snap.back().push_back(core_.host_block(b));
        h.snaps.push_back(std::move(s));
    }
    h.blocks.assign(blocks.begin() + static_cast<std::ptrdiff_t>(at), blocks.end());
    for (const int b : h.blocks) {
        r.page.push_back(core_.host_block(b));
        r.k16.push_back(core_.host_block_k16(b));
    }
    std::string err;
    if (!disk_->read(static_cast<size_t>(di), r, &err)) {
        std::fprintf(stderr, "engine: cache: a stored conversation could not be read, deleted: %s\n", err.c_str());
        host_free_.insert(host_free_.end(), blocks.rbegin(), blocks.rend());
        disk_->remove(static_cast<size_t>(di));
        ++st_.disk_failed;
        return true;
    }
    const bool whole = np == d.pages && which.size() == d.snaps.size();
    const size_t stored = d.tokens.size();   // d goes with the file below
    if (whole) {
        h.tokens = d.tokens;
        h.prompt = d.prompt;
    } else {   // a prefix of it: as close() leaves a conversation, its last snapshot at its end
        h.tokens.assign(d.tokens.begin(), d.tokens.begin() + pos);
        h.prompt = std::min(d.prompt, pos);
    }
    h.salt = d.salt;
    h.stamp = ++clock_;
    st_.disk_gb += static_cast<double>(n) * static_cast<double>(core_.host_block_bytes()) / 1e9;
    if (whole) disk_->remove(static_cast<size_t>(di));
    else ++st_.disk_partial;
    size_t slot = 0;
    while (slot < host_.size() && host_[slot].used) ++slot;
    if (slot == host_.size()) host_.emplace_back();
    host_[slot] = std::move(h);
    ++st_.disk_loads;
    const double ms = ms_since(t0);
    st_.disk_ms += ms;
    std::fprintf(stderr, "engine: cache: a stored conversation read (%s, %d of %zu tokens, %.1f MB) in %.1f ms\n",
                 whole ? "whole" : "part", pos, stored,
                 static_cast<double>(n) * static_cast<double>(core_.host_block_bytes()) / 1e6, ms);
    *hb = static_cast<int>(slot), *hpos = pos;
    return true;
}

bool ConvCache::disk_write(const HostConv& v, uint64_t stamp, std::string* error) {
    DiskStore::Write w;
    w.head.name = disk_name(v.salt, v.tokens);
    w.head.salt = v.salt;
    w.head.tokens = v.tokens;
    w.head.prompt = v.prompt;
    w.head.stamp = stamp;
    w.head.pages = static_cast<int>(v.blocks.size());
    for (const int b : v.blocks) {
        w.page.push_back(core_.host_block(b));
        if (core_.host_k16_bytes()) w.k16.push_back(core_.host_block_k16(b));
    }
    for (const HostSnap& s : v.snaps) {
        DiskSnap ds;
        ds.pos = s.pos;
        ds.info = s.info;
        w.head.snaps.push_back(std::move(ds));
        w.snap.emplace_back();
        for (const int b : s.blocks) w.snap.back().push_back(core_.host_block(b));
    }
    return disk_->write(w, error);
}

bool ConvCache::disk_save(std::string* note) {
    *note = "nothing to write";
    if (!disk_) return true;
    if (!host_on_) {
        *note = "the host tier is off: nothing written";
        return true;
    }
    std::string err;
    if (!wait_copies(&err)) {
        *note = "a copy failed: " + err;
        return false;
    }
    struct Item {
        uint64_t stamp = 0;
        int gpu = -1, host = -1;   // convs_ or host_ index
        uint64_t bytes = 0;
        std::string name;
    };
    std::vector<Item> items;
    const int sb = core_.host_snapshot_blocks();
    for (size_t c = 0; c < convs_.size(); ++c) {
        const Conv& v = convs_[c];
        if (!v.used || v.live || v.snaps.empty() || v.tokens.empty()) continue;
        if (static_cast<int>(v.pages.size() + v.snaps.size() * static_cast<size_t>(sb)) > core_.host_blocks()) continue;
        items.push_back({v.stamp, static_cast<int>(c), -1,
                         disk_->file_bytes(v.tokens.size(), v.salt.size(), static_cast<int>(v.pages.size()),
                                           static_cast<int>(v.snaps.size())),
                         disk_name(v.salt, v.tokens)});
    }
    for (size_t h = 0; h < host_.size(); ++h) {
        const HostConv& v = host_[h];
        if (!v.used || v.snaps.empty() || v.tokens.empty()) continue;
        items.push_back({v.stamp, -1, static_cast<int>(h),
                         disk_->file_bytes(v.tokens.size(), v.salt.size(), static_cast<int>(v.blocks.size()),
                                           static_cast<int>(v.snaps.size())),
                         disk_name(v.salt, v.tokens)});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.stamp > b.stamp; });
    uint64_t room = disk_->cap();
    std::set<std::string> names;
    std::vector<Item> chosen;
    for (Item& it : items)
        if (it.bytes <= room && names.insert(it.name).second) {   // equal tokens: the newer one only
            room -= it.bytes;
            chosen.push_back(std::move(it));
        }
    // stamps above every stored file's, the newest conversation the largest
    const uint64_t base = disk_->newest_stamp();
    bool ok = true;
    int wrote = 0;
    uint64_t wrote_bytes = 0;
    auto put = [&](const HostConv& v, size_t i) {
        std::string e;
        if (disk_write(v, base + (chosen.size() - i), &e)) {
            ++wrote, wrote_bytes += chosen[i].bytes;
        } else {
            std::fprintf(stderr, "engine: cache: a conversation was not stored: %s\n", e.c_str());
            names.erase(chosen[i].name);
            ok = false;
        }
    };
    for (size_t i = 0; i < chosen.size(); ++i)   // the host tier's own first, from its blocks
        if (chosen[i].host >= 0) put(host_[static_cast<size_t>(chosen[i].host)], i);
    for (size_t h = 0; h < host_.size(); ++h)    // then the tier is the staging room for the GPU pool's
        if (host_[h].used) host_free(static_cast<int>(h));
    for (size_t i = 0; i < chosen.size(); ++i) {
        if (chosen[i].gpu < 0) continue;
        uint64_t fs = 0, fp = 0;
        if (!evict_host(chosen[i].gpu, &fs, &fp, &err) || !wait_fence(fp, &err)) {
            *note = "a copy failed: " + err;
            return false;
        }
        for (size_t h = 0; h < host_.size(); ++h)   // the one conversation in the tier now
            if (host_[h].used) {
                put(host_[h], i);
                host_free(static_cast<int>(h));
            }
    }
    // the files of earlier stops that no request read: kept while the cap has room, newest first
    int kept = 0, deleted = 0;
    for (size_t c = 0; c < disk_->convs().size();) {
        const DiskConv& d = disk_->convs()[c];
        if (names.contains(d.name)) {   // written anew just now
            ++c;
        } else if (d.bytes <= room) {
            room -= d.bytes;
            ++kept, ++c;
        } else {
            disk_->remove(c);
            ++deleted;
        }
    }
    *note = std::format("wrote {} conversations ({:.2f} GB), kept {} older files, deleted {}", wrote, wrote_bytes / 1e9, kept,
                        deleted);
    return ok;
}

}  // namespace fp4::engine
