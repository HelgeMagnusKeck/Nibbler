// thinking.h - how long a reply may think. A part of its tokens is kept for the answer: without that a model that
// thinks for long would use them all and answer nothing.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

#include "sdk/api/kernel.h"
#include "server/api/fields.h"

namespace nibbler::api {

struct ThinkPlan {
    int32_t budget = 0;                    // tokens of thinking until it is ended; 0: no limit
    int32_t loop = 0;                      // equal tokens in a row that end it; 0: never
    std::span<const int32_t> wrap_up;      // what ends it at the budget: Facts::wrap_up, or only the closing token when
                                           // there is no room for the words
};

// For a reply of at most `max_tokens`. `opens`: the model opens the thinking itself, which takes one of them.
// `answer_room`: how many of them to keep for the answer; -1: a quarter, at least 512 and at most half, and none of less
// than 32. The client's own budget counts when it is smaller, and a client that asks for no limit gets none.
inline ThinkPlan plan_thinking(const Facts& facts, const Fields& fields, int64_t max_tokens, bool opens, int answer_room,
                               int loop) {
    ThinkPlan p;
    p.loop = loop;
    int64_t keep = 0;
    if (answer_room < 0) keep = max_tokens < 32 ? 0 : std::min(std::max<int64_t>(512, max_tokens / 4), max_tokens / 2);
    else if (answer_room > 0) keep = std::min<int64_t>(answer_room, max_tokens - 1);
    const auto words = static_cast<int64_t>(facts.wrap_up.size());
    const bool fits = words > 0 && max_tokens - keep - opens - words >= 1;
    p.wrap_up = fits ? facts.wrap_up : std::span(&facts.think_close, 1);
    int64_t budget = fields.think_budget;
    if (keep > 0 && !fields.think_free) {
        const int64_t room = max_tokens - keep - opens - (fits ? words : 0);
        if (budget <= 0 || budget > room) budget = room;
    }
    p.budget = static_cast<int32_t>(std::clamp<int64_t>(budget, 0, INT32_MAX));
    return p;
}

}  // namespace nibbler::api
