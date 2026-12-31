// settings.cpp - the option table, config.json and their checks (settings.h).
#include "settings.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <optional>

#include "sdk/json/json.h"

namespace fake_full {

using namespace nibbler;

namespace {

constexpr std::string_view kModelType = "nibbler-fake-full";

constexpr Option kOptions[] = {
    Option{"context", "context", "tokens one conversation may have, prompt and reply together", OptionKind::integer, "8192"}
        .titled("Context length"),
    {"slots", "slots", "requests that run at the same time", OptionKind::integer, "4"},
    {"round-ms", "roundMs", "how long a round takes, in milliseconds", OptionKind::real, "0"},
    {"load-ms", "loadMs", "how long loading takes, in milliseconds", OptionKind::integer, "0"},
    {"load-fail", "loadFail", "loading fails with this sentence", OptionKind::text},
    {"memory-mib", "memoryMib", "the GPU memory the plan claims, in MiB", OptionKind::integer, "0"},
    {"without", "without", "abilities to switch off, separated by commas, or all", OptionKind::text},
    {"shout", "shout", "answers in capital letters", OptionKind::flag, "off", "", true},
    {"effort", "effort", "how much the model thinks when a request does not say", OptionKind::choice, "none",
     "none|low|high", true},
    {"opens-thinking", "opensThinking", "the model opens its thinking itself, when a message gives it one", OptionKind::flag,
     "off", "", true},
    {"system-file", "systemFile", "a text file that stands before every conversation", OptionKind::path, "", "", true},
};

std::optional<std::string> read_file(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return std::nullopt;
    return std::string(std::istreambuf_iterator<char>(in), {});
}

Result<> switch_off(std::string_view list, Abilities& abilities) {
    while (!list.empty()) {
        const std::string_view name = list.substr(0, list.find(','));
        list.remove_prefix(std::min(name.size() + 1, list.size()));
        bool known = false;
        for_each_ability(abilities, [&](std::string_view ability, bool& on) {
            if (name == ability || name == "all") on = false, known = true;
        });
        if (!known) return fail("without: there is no ability '{}'", name);
    }
    return {};
}

}  // namespace

std::span<const Option> option_table() { return kOptions; }

std::filesystem::path path_of(std::string_view utf8) { return std::u8string(utf8.begin(), utf8.end()); }

Result<Model> read_model(std::string_view folder) {
    const auto text = read_file(path_of(folder) / "config.json");
    if (!text) return fail("{} has no config.json", folder);
    json::Document doc;
    if (!doc.parse(*text)) return fail("config.json is not JSON: {}", json::message(doc.error().code));
    const std::string_view type = doc.root()["model_type"].as_string();
    if (type != kModelType) return fail("the model is a '{}', not a '{}'", type, kModelType);
    const int64_t context = doc.root()["max_context"].as_int64();
    if (context < 64 || context > 1 << 20) return fail("config.json: max_context is {}", context);
    return Model{"fake-full", static_cast<int32_t>(context)};
}

Result<Settings> read_settings(const Start& start) {
    const auto model = read_model(start.folder);
    if (!model) return std::unexpected(model.error());
    const Options& o = *start.options;
    const auto between = [&](std::string_view name, int64_t low, int64_t high) -> Result<int64_t> {
        const int64_t v = o.integer(name);
        if (v < low || v > high) return fail("{} is {}: {} to {} are possible", name, v, low, high);
        return v;
    };
    const auto context = between("context", 64, model->max_context), slots = between("slots", 1, 64),
               load = between("load-ms", 0, 600'000), memory = between("memory-mib", 0, 1 << 20);
    for (const auto* v : {&context, &slots, &load, &memory})
        if (!*v) return std::unexpected(v->error());
    Settings s;
    s.context = static_cast<int32_t>(*context), s.slots = static_cast<int32_t>(*slots);
    s.load_ms = static_cast<double>(*load), s.memory = static_cast<uint64_t>(*memory) << 20;
    s.round_ms = o.real("round-ms");
    if (!(s.round_ms >= 0 && s.round_ms <= 60'000)) return fail("round-ms is {}: 0 to 60000 are possible", s.round_ms);
    s.load_fail = o.text("load-fail");
    s.shout = o.flag("shout");
    s.opens_thinking = o.flag("opens-thinking");
    for (const std::string_view e : {"none", "low", "high"})
        if (o.text("effort") == e) s.effort = e;   // a constant, unlike the option's text
    s.abilities = {true, true, true, true, true, true, true, true, true, true};
    NIBBLER_TRY(switch_off(o.text("without"), s.abilities));
    if (const std::string_view file = o.text("system-file"); !file.empty()) {
        auto text = read_file(path_of(file));
        if (!text) return fail("system-file: {} cannot be read", file);
        s.system = std::move(*text);
    }
    return s;
}

}  // namespace fake_full
