// lru.h - a map from text keys to shared values that lets the least recently used go when it is full: what the grammar
// cache keeps its texts, grammars and refusals in.
#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace nibbler::grammar {

// Bounded by count and by bytes (each entry's key plus the size its owner gives). Not locked: the owner locks.
template <class V>
class Lru {
public:
    Lru(size_t max_count, size_t max_bytes) : max_count_(max_count), max_bytes_(max_bytes) {}

    // Null on a miss. A hit is now the most recently used.
    std::shared_ptr<V> find(std::string_view key) {
        const auto it = by_key_.find(key);
        if (it == by_key_.end()) return nullptr;
        list_.splice(list_.begin(), list_, it->second);
        return it->second->value;
    }
    // Keeps `value` and lets the oldest go past the bounds. A key already there keeps its first value; one larger than
    // the byte bound is not kept. Returns what the key holds now, null when nothing.
    std::shared_ptr<V> insert(std::string key, std::shared_ptr<V> value, size_t bytes) {
        bytes += key.size();
        if (std::shared_ptr<V> kept = find(key)) return kept;
        if (!value || bytes > max_bytes_ || max_count_ == 0) return nullptr;
        list_.push_front(Entry{std::move(key), std::move(value), bytes});
        by_key_.emplace(list_.front().key, list_.begin());
        bytes_ += bytes;
        while (list_.size() > max_count_ || bytes_ > max_bytes_) {
            bytes_ -= list_.back().bytes;
            ++evictions_;
            by_key_.erase(list_.back().key);
            list_.pop_back();
        }
        return list_.front().value;
    }
    size_t count() const { return list_.size(); }
    size_t bytes() const { return bytes_; }
    uint64_t evictions() const { return evictions_; }

private:
    struct Entry {
        std::string key;
        std::shared_ptr<V> value;
        size_t bytes = 0;
    };
    size_t max_count_, max_bytes_, bytes_ = 0;
    uint64_t evictions_ = 0;
    std::list<Entry> list_;   // front: the most recently used
    std::unordered_map<std::string_view, typename std::list<Entry>::iterator> by_key_;   // the keys view the entries'
};

}  // namespace nibbler::grammar
