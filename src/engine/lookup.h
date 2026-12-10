// lookup.h - prompt-lookup drafting on the host (beside the DFlash 2 drafter; design A13 "lookup drafts"): the longest recent suffix match of the sequence (prompt + output) in its own earlier text proposes the
// tokens that followed it, and a small cost rule picks how many of them go into the next window.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "src/engine/policy.h"

namespace fp4::engine {

class PromptLookup {
public:
    static constexpr int kMaxMatch = 64;      // suffix lengths are counted up to this
    static constexpr int kMaxTries = 4096;    // earlier occurrences of the last token looked at (newest first)

    void clear();
    void push(int32_t token);
    void push(std::span<const int32_t> tokens);
    std::span<const int32_t> tokens() const { return seq_; }

    // The longest suffix of the sequence that also ends at an earlier position j (newest j on ties), and the tokens
    // that followed it there: seq[j + 1 .. n - 1] (avail of them; they may overlap the suffix itself).
    struct Match {
        int length = 0;    // 0: the last token never occurred before
        int start = 0;     // index of the first proposed token
        int avail = 0;
    };
    Match find() const;

private:
    std::vector<int32_t> seq_;
    std::vector<int32_t> prev_;                   // previous index with the same token, -1 if none
    std::unordered_map<int32_t, int32_t> last_;   // token -> its newest index
};

// How many drafts to offer: maximise the expected tokens per millisecond of the round,
//   E(D) / T(1 + D),  E(D) = 1 + a + a^2 + .. + a^D,
// where a is the estimated chance that a draft is accepted given the one before it was (a geometric model, kept per
// class of match length: 1, 2, 3, 4-5, 6-8, 9-15, 16+ tokens, from a prior plus every round's outcome), and T(W) is
// the round cost of policy.h (measured table + online offset). D <= max_drafts.
class WindowPolicy {
public:
    static constexpr int kClasses = 7;
    WindowPolicy();
    static int length_class(int match_length);
    // The best D and its E/T (tokens per ms) in *value; drafter: the round also runs the DFlash 2 block.
    int drafts(int match_length, int max_drafts, const RoundCost& cost, bool drafter, double* value = nullptr) const;
    // A round that offered `offered` drafts of a match of `match_length` and kept `accepted` of them; `rejected`:
    // draft accepted + 1 was seen and refused (false when the round ended at a stop token or the budget).
    void update(int match_length, int offered, int accepted, bool rejected);
    double acceptance(int match_length) const;

private:
    std::array<double, kClasses> ok_{}, bad_{};
};

}  // namespace fp4::engine
