// kernel.cpp - the full fake kernel's descriptor: what the server learns from the file.
#include <chrono>
#include <format>
#include <thread>

#include "engine.h"
#include "front.h"
#include "settings.h"

namespace fake_full {

using namespace nibbler;

namespace {

Result<std::unique_ptr<Front>> front(const Start& start) {
    const auto model = read_model(start.folder);
    if (!model) return std::unexpected(model.error());
    const auto settings = read_settings(start);
    if (!settings) return std::unexpected(settings.error());
    return std::make_unique<FullFront>(*settings, *model);
}

Result<Need> plan(const Start& start) {
    const auto s = read_settings(start);
    if (!s) return std::unexpected(s.error());
    if (start.pool > 0 && start.pool < s->pool_min())
        return fail("a context of {} tokens needs {} bytes for conversations, not {}", s->context, s->pool_min(),
                    start.pool);
    Need n;
    n.device_fixed = s->memory;
    n.pool_min = s->pool_min(), n.pool_want = s->pool_want(), n.pool_per_token = Settings::kBytesPerToken;
    n.context = s->context, n.slots = s->slots;
    n.load_seconds = s->load_ms / 1000;
    n.abilities = s->abilities;
    n.detail = std::format("{{\"weights\":{},\"conversations\":{},\"freed\":{}}}", s->memory, s->pool_want(),
                           start.freed ? start.freed->ram : 0);
    return n;
}

Result<std::unique_ptr<Engine>> open(const Start& start) {
    const auto need = plan(start);
    if (!need) return std::unexpected(need.error());
    const auto s = read_settings(start);
    if (!s) return std::unexpected(s.error());
    std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(s->load_ms));
    if (!s->load_fail.empty()) return fail(Fault::broken, "{}", s->load_fail);
    start.host->log(Host::Level::info,
                    std::format("the full fake model is loaded: {} tokens, {} slots", s->context, s->slots));
    return std::make_unique<FullEngine>(static_cast<const FullFront&>(*start.front), *s,
                                        start.pool ? start.pool : s->pool_want(), start.store, start.turns);
}

const Kernel kernel = {
    .name = "fake-full",
    .version = "1.0.0",
    .commit = "",
    .options = option_table(),
    .probe = read_model,
    .front = front,
    .plan = plan,
    .open = open,
};

}  // namespace
}  // namespace fake_full

NIBBLER_KERNEL(fake_full::kernel)
