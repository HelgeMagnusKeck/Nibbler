// lookup.cpp - prompt-lookup drafting and the window rule (see lookup.h).
#include "src/engine/lookup.h"

#include <algorithm>

namespace fp4::engine {

void PromptLookup::clear() {
    seq_.clear();
    prev_.clear();
    last_.clear();
}

void PromptLookup::push(int32_t token) {
    const auto it = last_.find(token);
    prev_.push_back(it == last_.end() ? -1 : it->second);
    last_[token] = static_cast<int32_t>(seq_.size());
    seq_.push_back(token);
}

void PromptLookup::push(std::span<const int32_t> tokens) {
    for (int32_t t : tokens) push(t);
}

PromptLookup::Match PromptLookup::find() const {
    Match best;
    const int n = static_cast<int>(seq_.size());
    if (n < 2) return best;
    const int32_t* s = seq_.data();
    int tries = 0;
    for (int j = prev_[static_cast<size_t>(n) - 1]; j >= 0 && tries < kMaxTries; j = prev_[static_cast<size_t>(j)], ++tries) {
        int len = 1;   // s[j] == s[n - 1]
        while (len < kMaxMatch && j - len >= 0 && s[j - len] == s[n - 1 - len]) ++len;
        if (len > best.length) {
            best = {len, j + 1, n - 1 - j};
            if (len == kMaxMatch) break;
        }
    }
    return best;
}

// ------------------------------------------------------------------------------------------------ window rule

namespace {

// Prior acceptance per class (match length 1, 2, 3, 4-5, 6-8, 9-15, 16+) and its weight in rounds' worth of drafts.
// 16+ is optimistic on purpose (0.95, was 0.90): at 0.90 a 31-draft lookup window never beat an 8-row DFlash round
// that keeps all 7 drafts, so a verbatim copy was never tried and the class never learnt its real rate (near 1); a
// wrong try costs one round and the class learns from it (README "Draft source choice").
constexpr double kPrior[WindowPolicy::kClasses] = {0.20, 0.35, 0.50, 0.60, 0.70, 0.80, 0.95};
constexpr double kPriorWeight = 4.0;
constexpr double kMemory = 64.0;   // counts are scaled down beyond this many observations (recent rounds weigh more)

}  // namespace

WindowPolicy::WindowPolicy() {
    for (int c = 0; c < kClasses; ++c) ok_[c] = kPrior[c] * kPriorWeight, bad_[c] = (1.0 - kPrior[c]) * kPriorWeight;
}

int WindowPolicy::length_class(int L) {
    return L <= 3 ? std::max(L, 1) - 1 : L <= 5 ? 3 : L <= 8 ? 4 : L <= 15 ? 5 : 6;
}

double WindowPolicy::acceptance(int L) const {
    const int c = length_class(L);
    return ok_[c] / (ok_[c] + bad_[c]);
}

int WindowPolicy::drafts(int L, int max_drafts, const RoundCost& cost, bool drafter, double* value) const {
    double best = 1.0 / cost.ms(1, drafter);
    int best_d = 0;
    if (L > 0 && max_drafts > 0) {
        const double a = acceptance(L);
        double e = 1.0, term = 1.0;
        for (int d = 1; d <= max_drafts; ++d) {
            term *= a;
            e += term;
            const double v = e / cost.ms(1 + d, drafter);
            if (v > best) best = v, best_d = d;
        }
    }
    if (value) *value = best;
    return best_d;
}

void WindowPolicy::update(int L, int offered, int accepted, bool rejected) {
    if (offered <= 0) return;
    const int c = length_class(L);
    ok_[c] += accepted;
    bad_[c] += rejected ? 1.0 : 0.0;
    const double total = ok_[c] + bad_[c];
    if (total > kMemory) ok_[c] *= kMemory / total, bad_[c] *= kMemory / total;
}

}  // namespace fp4::engine
