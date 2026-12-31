// kernel.cpp - the fake kernel's descriptor: what the server learns from the file.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>

#include "engine.h"
#include "front.h"
#include "sdk/json/json.h"

namespace fake {

using namespace nibbler;

namespace {

constexpr Option kOptions[] = {
    {"context", "context", "tokens one conversation may have, prompt and reply together", OptionKind::integer, "4096"},
    {"slots", "slots", "requests that run at the same time", OptionKind::integer, "2"},
    {"round-ms", "roundMs", "how long a round takes, in milliseconds", OptionKind::real, "0"},
};

Result<Model> probe(std::string_view folder) {
    const std::u8string_view name(reinterpret_cast<const char8_t*>(folder.data()), folder.size());
    std::ifstream in(std::filesystem::path(name) / "config.json", std::ios::binary);
    if (!in) return fail("{} has no config.json", folder);
    const std::string text(std::istreambuf_iterator<char>(in), {});
    json::Document doc;
    if (!doc.parse(text)) return fail("config.json is not JSON: {}", json::message(doc.error().code));
    if (doc.root()["model_type"].as_string() != "nibbler-fake")
        return fail("the model is a '{}', not a 'nibbler-fake'", doc.root()["model_type"].as_string());
    const int64_t context = doc.root()["max_context"].as_int64();
    if (context < 16 || context > 1 << 20) return fail("config.json: max_context is {}", context);
    return Model{"fake", static_cast<int32_t>(context)};
}

Result<std::unique_ptr<Front>> front(const Start& start) {
    const auto model = probe(start.folder);
    if (!model) return std::unexpected(model.error());
    return std::make_unique<FakeFront>(model->max_context);
}

Result<EngineOptions> engine_options(const Start& start) {
    const auto model = probe(start.folder);
    if (!model) return std::unexpected(model.error());
    EngineOptions o;
    const int64_t context = start.options->integer("context"), slots = start.options->integer("slots");
    if (context < 16 || context > model->max_context)
        return fail("context is {}: 16 to {} are possible", context, model->max_context);
    if (slots < 1 || slots > 64) return fail("slots is {}: 1 to 64 are possible", slots);
    o.context = static_cast<int32_t>(context), o.slots = static_cast<int32_t>(slots);
    o.round_ms = std::max(0.0, start.options->real("round-ms"));
    return o;
}

Result<Need> plan(const Start& start) {
    const auto o = engine_options(start);
    if (!o) return std::unexpected(o.error());
    Need n;
    n.context = o->context, n.slots = o->slots;
    n.abilities.turns = true;
    return n;
}

Result<std::unique_ptr<Engine>> open(const Start& start) {
    auto o = engine_options(start);
    if (!o) return std::unexpected(o.error());
    o->turns = start.turns;
    return std::make_unique<FakeEngine>(static_cast<const FakeFront&>(*start.front), *o);
}

const Kernel kernel = {
    .name = "fake",
    .version = "1.0.0",
    .commit = "",
    .options = kOptions,
    .probe = probe,
    .front = front,
    .plan = plan,
    .open = open,
};

}  // namespace
}  // namespace fake

NIBBLER_KERNEL(fake::kernel)
