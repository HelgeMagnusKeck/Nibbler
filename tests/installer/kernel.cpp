// kernel.cpp - stand-ins for the kernels whose earlier installations the installer converts: their names and the keys of
// their options, and nothing else. A folder is their model when its config.json holds the kernel's name. Compiled once
// for each, with KERNEL_QWEN4, KERNEL_NANO5 or KERNEL_CASCADE3 and with its version in KERNEL_VERSION.
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "sdk/api/kernel.h"

namespace {

using namespace nibbler;

constexpr OptionKind kFlag = OptionKind::flag, kInt = OptionKind::integer, kReal = OptionKind::real, kText = OptionKind::text,
                     kPath = OptionKind::path, kChoice = OptionKind::choice;

#define OPTION(key, kind) {key, key, "", kind}

constexpr Option kOptions[] = {
    OPTION("context", kInt), OPTION("slots", kInt), OPTION("kv8", kFlag), OPTION("snapshots", kInt), OPTION("snapStride", kInt),
    OPTION("unknownCallsAsText", kFlag), OPTION("promptChunk", kInt),
#if defined(KERNEL_QWEN4)
#define NAME "qwen4"
    OPTION("drafter", kPath), OPTION("w4", kFlag), OPTION("w4File", kPath), OPTION("kvGib", kReal), OPTION("kvOnDemand", kFlag),
    OPTION("hostCacheGib", kReal), OPTION("kvDiskGib", kReal), OPTION("promptK8Min", kInt), OPTION("promptSliceMs", kReal),
    OPTION("agentSliceMs", kReal), {"copyWide", "copyWide", "", kChoice, "", "128|64|off"}, OPTION("copyCorpusMib", kInt),
    OPTION("vision", kFlag),
    OPTION("ngramSsd", kFlag), OPTION("ngramCacheMib", kInt), {"ngramBits", "ngramBits", "", kChoice, "8", "8|5|4"},
    OPTION("ultra", kFlag), OPTION("ultraAccept", kFlag), OPTION("ultraAcceptSampled", kFlag),
#elif defined(KERNEL_NANO5)
#define NAME "nano5"
    OPTION("contextStrict", kFlag), OPTION("kvPool", kFlag), OPTION("kvDiskGib", kReal), OPTION("trunk8", kFlag),
    OPTION("router8", kFlag), OPTION("headScreen", kInt), OPTION("trunk4", kText), OPTION("trunk4File", kPath),
    {"promptA8", "promptA8", "", kChoice, "0", "0|1|2"}, OPTION("promptT4x2", kFlag), OPTION("promptGdpc", kFlag),
    OPTION("promptDsa8", kFlag), OPTION("mtp", kInt), OPTION("mtpAuto", kFlag), OPTION("mtpSample", kFlag), OPTION("copy", kInt),
    {"copyWide", "copyWide", "", kChoice, "0", "0|64|128"}, OPTION("vision", kFlag),
#else
#define NAME "cascade3"
    OPTION("drafter", kPath), OPTION("hostCacheGib", kReal), OPTION("copy", kFlag), OPTION("copyWide", kInt),
    OPTION("prompt4bit", kFlag), OPTION("warmHold", kReal),
#endif
};

Result<Model> probe(std::string_view folder) {
    std::ifstream f(std::filesystem::path(std::u8string(folder.begin(), folder.end())) / "config.json");
    const std::string text{std::istreambuf_iterator<char>(f), {}};
    if (text.find(NAME) == std::string::npos) return fail("its config.json is not one of " NAME);
    return Model{NAME, 1000000};
}

// Enough of a front for --plan; nobody talks to these models
class StandInFront final : public Front {
public:
    const Facts& facts() const override { return facts_; }
    Result<std::unique_ptr<Prompt>> chat(std::string_view, const RenderOptions&) const override { return fail("no"); }
    Result<std::unique_ptr<Prompt>> prompt(std::string_view, bool) const override { return fail("no"); }
    Result<std::unique_ptr<Prompt>> prompt(std::span<const int32_t>) const override { return fail("no"); }
    std::unique_ptr<Parser> parser(const Prompt&) const override { return nullptr; }
    void encode(std::string_view, bool, std::vector<int32_t>&) const override {}
    std::string_view token_bytes(int32_t) const override { return {}; }
    bool special(int32_t) const override { return false; }

private:
    Facts facts_{.model_id = NAME, .vocab = 1, .max_context = 1000000};
};

Result<Need> plan(const Start& start) {
    Need n;
    n.context = static_cast<int32_t>(start.options->integer("context"));
    n.slots = 1;
    return n;
}

const Kernel kernel = {
    .name = NAME, .version = KERNEL_VERSION, .commit = "0123456789abcdef0123456789abcdef01234567", .options = kOptions, .probe = probe,
    .front = [](const Start&) -> Result<std::unique_ptr<Front>> { return std::make_unique<StandInFront>(); },
    .plan = plan,
    .open = [](const Start&) -> Result<std::unique_ptr<Engine>> { return fail("this kernel only stands in for one"); },
};

}  // namespace

NIBBLER_KERNEL(kernel)
