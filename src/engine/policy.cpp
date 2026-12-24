// policy.cpp - round cost, DFlash 2 draft calibration and the E/T rule of design A13 (see policy.h).
#include "src/engine/policy.h"

#include <algorithm>
#include <cmath>

namespace fp4::engine {
namespace {

// Round time in ms per rows W of one slot without the drafter block, linear in between: wall ms of `batch_probe
// rounds` (one slot of a core opened with 8 slots, as the server's; NVIDIA checkpoint, served set with kv8 and
// Key16), the per-W medians of four runs and both forms (the drafter form minus its 1.5 ms) fitted by two lines,
// 1..8 rows (1.12 ms a row) and 9..32 (0.80 ms a row, a step of 3 ms after the eighth row, where the 1..8-row
// kernels end); no median is more than 1.1 ms off its line (README "Round cost check", lever 72, 2026-12-22). The
// 2026-12-08 table priced 9..32 rows 6-16 % low against the 8-row round and 2..3 rows 4-6 % high. The drafter block
// adds kDrafterMs to any W (the median of the two forms' difference). RoundCost learns the remaining offset per
// drafter flag from the rounds it observes.
struct Point {
    int rows;
    double ms;
};
constexpr Point kRound[] = {{1, 19.1}, {8, 26.9}, {9, 30.0}, {32, 48.4}};
constexpr double kDrafterMs = 1.5;
// Wide copy rounds: ms over the 32-row round of a 64- / 128-row bucket (RoundCost::ms; README "Wide copy rounds":
// server rounds of the benchmark's edits and rewrites, 2026-12-17, with the head's screen once for all rows and the
// K8 tiles from 33 rows: 32 rows 36 ms, 128 rows 76 ms, medians; 64 rows from Core::profile, 46.6 against 30.4 ms).
// Each request learns its own offset from its first wide round on.
constexpr double kWideExtra[2] = {19.0, 40.0};
int wide_bucket(int rows) { return rows <= 64 ? 0 : 1; }
constexpr double kOffsetWeight = 0.15;      // EWMA weight of a new round's offset

// Prior survival by the walk's share q (bin centre), worth kPriorWeight rounds; counts decay beyond kMemory.
constexpr double kPriorWeight = 3.0;
constexpr double kMemory = 96.0;
double prior_survival(double q) { return std::clamp(0.10 + 0.85 * q, 0.05, 0.95); }

}  // namespace

double RoundCost::prior(int rows, bool drafter) {
    constexpr int n = static_cast<int>(sizeof kRound / sizeof kRound[0]);
    auto pick = [&](const Point& p) { return p.ms + (drafter ? kDrafterMs : 0.0); };
    if (rows <= kRound[0].rows) return pick(kRound[0]);
    for (int i = 1; i < n; ++i)
        if (rows <= kRound[i].rows) {
            const double f = static_cast<double>(rows - kRound[i - 1].rows) / (kRound[i].rows - kRound[i - 1].rows);
            return pick(kRound[i - 1]) + f * (pick(kRound[i]) - pick(kRound[i - 1]));
        }
    return pick(kRound[n - 1]);
}

// T(n, R) for n >= 2 slots: ms of a round with the drafter block for all n slots (batch_probe rounds, 2026-12-08, build
// d8, one draft_round call for all slots; median of 3, lightly smoothed), at R = w n for w rows per slot; between the
// table's slot counts linear in n, between its rows linear in R, beyond its last R the last slope. Without the
// drafter block: minus the row's drafter cost.
namespace {
struct SlotRow {
    int n;
    Point at[8];
    int count;
    double drafter;
};
constexpr SlotRow kSlots[] = {
    {2, {{2, 22.9}, {4, 26.1}, {6, 27.8}, {8, 30.0}, {12, 33.5}, {16, 36.3}, {24, 41.8}, {32, 46.5}}, 8, 2.0},
    {3, {{3, 26.1}, {6, 30.3}, {9, 32.8}, {12, 35.5}, {18, 39.6}, {24, 44.1}}, 6, 2.5},
    {4, {{4, 27.9}, {8, 32.4}, {12, 36.4}, {16, 39.0}, {24, 46.0}, {32, 51.0}}, 6, 3.0},
    {6, {{6, 32.6}, {12, 39.4}, {18, 45.9}, {24, 49.2}}, 4, 3.5},
    {8, {{8, 35.7}, {16, 44.3}, {24, 50.9}, {32, 56.0}}, 4, 3.5},
    {10, {{10, 40.7}, {20, 52.7}, {30, 57.2}}, 3, 4.5},
    {12, {{12, 42.4}, {24, 55.6}}, 2, 4.5},
    {16, {{16, 49.2}, {32, 63.5}}, 2, 5.5},
};
double slot_row(const SlotRow& s, int rows, bool drafter) {
    const Point* p = s.at;
    const int n = s.count;
    double v;
    if (rows <= p[0].rows) v = p[0].ms;
    else {
        int i = 1;
        while (i < n - 1 && rows > p[i].rows) ++i;
        v = p[i - 1].ms + (rows - p[i - 1].rows) * (p[i].ms - p[i - 1].ms) / (p[i].rows - p[i - 1].rows);
    }
    return drafter ? v : v - s.drafter;
}

// T(n, R) of a many-row window of several slots (R > 32 rows: the 64- or 128-row graph, README "Many-row windows of
// several slots"), as a multiple of the 32-row round of the same slot count, both measured in one session: `batch_probe
// serve rounds 5` (2026-12-23, branch pr-l20; one slot per task, the NVIDIA checkpoint, the server's forms with kv8 and
// Key16; median of 5, 16 and 32 slots the mean of two runs; ms with the drafter block for every slot, two draft_round
// calls above 16; 12 and 24 slots at 32 rows extrapolated by their last slope, 2 slots at 128 rows taken from 4). The
// narrow table above is older (this session's rounds took 0.54-0.74 of its times) and keeps its shape: this
// session's times in place of it made 4 and 8 at once take fewer rows and lose 10-14 % (one run each). Re-measured
// after levers 20c-20h (2026-12-23, branch pr-kmany, seven runs on a warm, busy GPU; each point the median of its run's
// ratio): 48-64 rows 5-22 % less of the 32-row round, 96-128 rows 0-9 % less. That table in place of this one made 4
// and 8 at once 4.4 / 1.5 % slower (`batch_probe serve speed`, greedy, two A B B A; at 4 one round of 161 differed, at
// 8 4.36 rows per slot-round against 3.96, rounds 8.6 % longer for 4.9 % more tokens each) and gained nothing sure at
// 16 / 32 (+1.4 / +0.9 %; the App's at-once test -2.4 / +0.6 %), so this one stays. Between the points linear in R,
// before the first point and beyond the last the nearest segment's slope (the step from the 32-row graph lies in that
// line: 4 slots 30.9 ms at 32 rows, 47.3 at 48); between slot counts linear in n.
struct ManyRow {
    int n;
    double at32;   // ms of the 32-row round (narrow graph, at most 16 drafted)
    Point at[4];
    int count;
    double drafter;
};
constexpr ManyRow kMany[] = {
    {2, 31.7, {{64, 50.9}, {128, 65.3}}, 2, 1.6},
    {4, 30.9, {{48, 47.3}, {64, 49.4}, {128, 65.3}}, 3, 1.2},
    {8, 37.7, {{48, 50.7}, {64, 55.7}, {96, 63.0}, {128, 70.2}}, 4, 3.8},
    {12, 38.3, {{36, 47.4}, {48, 53.7}, {72, 58.5}, {96, 66.0}}, 4, 3.4},
    {16, 39.6, {{48, 49.9}, {64, 57.3}, {96, 64.6}, {128, 71.8}}, 4, 4.7},
    {24, 44.4, {{48, 60.6}, {72, 69.3}, {96, 74.6}}, 3, 7.6},
    {32, 46.5, {{64, 69.3}, {96, 77.5}, {128, 83.9}}, 3, 8.7},
};
// the many-row round over the 32-row round with the drafter block
double many_ratio(const ManyRow& s, int rows, bool drafter) {
    const Point* p = s.at;
    int i = 1;
    while (i < s.count - 1 && rows > p[i].rows) ++i;
    const double v = p[i - 1].ms + (rows - p[i - 1].rows) * (p[i].ms - p[i - 1].ms) / (p[i].rows - p[i - 1].rows);
    return (drafter ? v : v - s.drafter) / s.at32;
}
template <class Row, size_t K>
double by_slots(const Row (&t)[K], int n, int rows, bool drafter, double (*row)(const Row&, int, bool)) {
    constexpr int k = static_cast<int>(K);
    if (n <= t[0].n) return row(t[0], rows, drafter);
    if (n >= t[k - 1].n) return row(t[k - 1], rows, drafter);
    int i = 0;
    while (t[i + 1].n < n) ++i;
    const Row &a = t[i], &b = t[i + 1];
    if (n == a.n) return row(a, rows, drafter);
    const double f = static_cast<double>(n - a.n) / (b.n - a.n);
    return row(a, rows, drafter) + f * (row(b, rows, drafter) - row(a, rows, drafter));
}
}  // namespace

double RoundCost::prior_slots(int n, int rows, bool drafter) {
    if (n <= 1) return prior(rows, drafter);
    if (rows > 32) return by_slots(kSlots, n, 32, true, slot_row) * by_slots(kMany, n, rows, drafter, many_ratio);
    return by_slots(kSlots, n, rows, drafter, slot_row);
}

// One slot: a form not seen yet takes the other form's learnt offset. The drafter block's own cost is in the prior,
// the rest of the prior's error (an older build's round times) is shared. Without this, the form without the drafter
// block (long lookup windows) kept the prior's old times (8-12 ms too slow) until it happened to run once, and a
// rewrite went on with 8-row DFlash rounds although 32-row lookup rounds keep 31 drafts (README "Draft source choice").
// The Generator's RoundCost starts fresh with every request. (Several slots: the Batch's scales live across requests.)
double RoundCost::ms(int rows, bool drafter) const {
    if (slots_ > 1) return std::max(1.0, prior_slots(slots_, std::max(rows, slots_), drafter) * scale_[drafter]);
    if (rows > 32) {
        const int b = wide_bucket(rows);
        return ms(32, drafter) + std::max(0.0, kWideExtra[b] + wide_off_[b]);
    }
    const int f = drafter ? 1 : 0;
    const double o = seen_[f] || !seen_[1 - f] ? offset_[f] : offset_[1 - f];
    return std::max(1.0, prior(rows, drafter) + o);
}

void RoundCost::observe(int rows, bool drafter, double ms) {
    if (!(ms > 0) || ms > 1000) return;
    if (slots_ > 1) {
        const double r = ms / prior_slots(slots_, std::max(rows, slots_), drafter);
        double& s = scale_[drafter];
        s = seen_multi_[drafter]++ ? s + kOffsetWeight * (r - s) : r;
        return;
    }
    if (rows > 32) {
        const int b = wide_bucket(rows);
        const double d = ms - RoundCost::ms(32, drafter) - kWideExtra[b];
        double& o = wide_off_[b];
        o = wide_seen_[b]++ ? o + kOffsetWeight * (d - o) : d;
        return;
    }
    const double d = ms - prior(rows, drafter);
    double& o = offset_[drafter];
    o = seen_[drafter]++ ? o + kOffsetWeight * (d - o) : d;
}

DraftCalibration::DraftCalibration() {
    for (int c = 0; c < 2; ++c)
        for (int b = 0; b < kBins; ++b) {
            const double p = prior_survival((b + 0.5) / kBins);
            ok_[c][b] = p * kPriorWeight, bad_[c][b] = (1.0 - p) * kPriorWeight;
        }
}

int DraftCalibration::bin(float q) {
    const int b = static_cast<int>(q * kBins);
    return std::clamp(b, 0, kBins - 1);
}

double DraftCalibration::survival(bool sampled, float q) const {
    const int b = bin(q);
    return ok_[sampled][b] / (ok_[sampled][b] + bad_[sampled][b]);
}

void DraftCalibration::update(bool sampled, std::span<const float> q, int offered, int accepted, bool rejected) {
    offered = std::min(offered, static_cast<int>(q.size()));
    for (int j = 0; j < offered; ++j) {
        const int b = bin(q[static_cast<size_t>(j)]);
        if (j < accepted) ok_[sampled][b] += 1;
        else if (rejected) bad_[sampled][b] += 1;
        else break;
        const double t = ok_[sampled][b] + bad_[sampled][b];
        if (t > kMemory) ok_[sampled][b] *= kMemory / t, bad_[sampled][b] *= kMemory / t;
        if (j >= accepted) break;
    }
}

AltCalibration::AltCalibration() {
    for (int c = 0; c < 2; ++c)
        for (int k = 0; k < kAlts; ++k)
            for (int b = 0; b < kBins; ++b) {
                const double p = std::clamp(0.8 * (b + 0.5) / kBins, 0.02, 0.9);
                ok_[c][k][b] = p * kPriorWeight, bad_[c][k][b] = (1.0 - p) * kPriorWeight;
            }
}

double AltCalibration::chance(bool sampled, int k, float share) const {
    const int b = std::clamp(static_cast<int>(share * kBins), 0, kBins - 1);
    return ok_[sampled][k][b] / (ok_[sampled][k][b] + bad_[sampled][k][b]);
}

void AltCalibration::update(bool sampled, int k, float share, bool drawn) {
    const int b = std::clamp(static_cast<int>(share * kBins), 0, kBins - 1);
    double &o = ok_[sampled][k][b], &x = bad_[sampled][k][b];
    (drawn ? o : x) += 1;
    const double t = o + x;
    if (t > kMemory) o *= kMemory / t, x *= kMemory / t;
}

int best_tree(const DraftCalibration& cal, const AltCalibration& alt, const RoundCost& cost, bool sampled,
              std::span<const float> q, std::span<const float> alt_q, int max_rows, int max_leaves, bool drafter,
              int* leaves, double* value) {
    const int max_drafts = std::min(max_rows - 1, static_cast<int>(q.size()));
    max_leaves = std::min(max_leaves, static_cast<int>(alt_q.size()));
    double c = 1.0, e = 1.0, best = 1.0 / cost.ms(1, drafter);
    int best_d = 0, best_l = 0;
    for (int d = 1; d <= max_drafts; ++d) {
        c *= cal.survival(sampled, q[static_cast<size_t>(d) - 1]);
        e += c;
        double ea = e;
        for (int l = 0; l <= max_leaves && 1 + d + l <= max_rows; ++l) {
            if (l) ea += alt.chance(sampled, l - 1, alt_q[static_cast<size_t>(l) - 1]);
            const double v = ea / cost.ms(1 + d + l, drafter);
            if (v > best) best = v, best_d = d, best_l = l;
        }
    }
    if (leaves) *leaves = best_l;
    if (value) *value = best;
    return best_d;
}

int best_dflash(const DraftCalibration& cal, const RoundCost& cost, bool sampled, std::span<const float> q,
                int max_drafts, bool drafter, double* value) {
    max_drafts = std::min(max_drafts, static_cast<int>(q.size()));
    double c = 1.0, e = 1.0, best = 1.0 / cost.ms(1, drafter);
    int best_d = 0;
    for (int d = 1; d <= max_drafts; ++d) {
        c *= cal.survival(sampled, q[static_cast<size_t>(d) - 1]);
        e += c;
        const double v = e / cost.ms(1 + d, drafter);
        if (v > best) best = v, best_d = d;
    }
    if (value) *value = best;
    return best_d;
}

int stop_dflash(const DraftCalibration& cal, const RoundCost& cost, bool sampled, std::span<const float> q,
                int max_drafts, bool drafter, double* value, double* first) {
    max_drafts = std::min(max_drafts, static_cast<int>(q.size()));
    double c = 1.0, e = 1.0;
    int d = 0;
    if (first) *first = 1.0 / cost.ms(1, drafter);
    for (int j = 1; j <= max_drafts; ++j) {
        const double f = cal.survival(sampled, q[static_cast<size_t>(j) - 1]);
        const double stop = e / cost.ms(j, drafter);
        double cc = c * f, ee = e + cc, go = ee / cost.ms(j + 1, drafter);
        for (int k = j + 1; k <= max_drafts; ++k) {
            cc *= f, ee += cc;
            go = std::max(go, ee / cost.ms(k + 1, drafter));
        }
        if (j == 1 && first) *first = std::max(stop, go);
        if (go <= stop) break;
        c *= f, e += c, d = j;
    }
    if (value) *value = e / cost.ms(1 + d, drafter);
    return d;
}

int best_leaves(const AltCalibration& alt, const RoundCost& cost, bool sampled, double e, int rows,
                std::span<const float> alt_q, int max_leaves, int max_rows, bool drafter) {
    max_leaves = std::min(max_leaves, static_cast<int>(alt_q.size()));
    double best = e / cost.ms(rows, drafter), ea = e;
    int best_l = 0;
    for (int l = 1; l <= max_leaves && rows + l <= max_rows; ++l) {
        ea += alt.chance(sampled, l - 1, alt_q[static_cast<size_t>(l) - 1]);
        const double v = ea / cost.ms(rows + l, drafter);
        if (v > best) best = v, best_l = l;
    }
    return best_l;
}

}  // namespace fp4::engine
