// routes.h - the experts view: which experts of a mixture-of-experts model each token took (GET /api/routes).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "sdk/api/kernel.h"

namespace nibbler::watch {

inline constexpr size_t kRoutesPerAnswer = 512;   // what to ask Engine::routes for at most

// Appends the answer. `front`: of the loaded model; null when none is. `records`, `next`: what Engine::routes(since,
// kRoutesPerAnswer) gave; none for a model without routes, whose layers, experts and top_k are 0.
//
//     {"model", "layers", "experts", "top_k", "next", "dropped",
//      "tokens": [{"seq", "request", "slot", "id", "text", "experts": [layers * top_k numbers, layer by layer]}]}
//
// "next" is the `since` of the next call. "dropped": records between `since` and the first one here are lost, because
// the engine keeps only the newest, or because another model was loaded meanwhile. Any thread.
void routes_json(std::string& out, const Front* front, std::string_view model, std::span<const Route> records,
                 uint64_t since, uint64_t next);

}  // namespace nibbler::watch
