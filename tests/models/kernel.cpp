// kernel.cpp - a kernel whose loading can be watched: it takes as long as its option says, it fails while the model
// folder holds a file named "broken". It refuses to have two engines at once, and one that
// takes turns works all the time and says so in the log, so that a test sees whether two work at once.
// Its GPU is a folder, TEST_GPU, which all these kernels share as they would share a real one: the file <maker> says
// what is free while nothing is loaded, or "none"; every engine leaves a file with what it uses. A kernel for nvidia
// counts what it holds itself, one for amd what all of them hold.
// Built once for each name in TEST_NAME, with the maker of its GPU in TEST_MAKER: the server sees different kernels.
#include <atomic>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <thread>

#include "sdk/api/kernel.h"

namespace {

using namespace nibbler;

constexpr Option kOptions[] = {
    {"load-ms", "loadMs", "how long loading takes, in milliseconds", OptionKind::integer, "0"},
    {"mib", "mib", "GPU memory it needs, in MiB", OptionKind::integer, "0"},
    {"pinned-mib", "pinnedMib", "system memory it needs, in MiB", OptionKind::integer, "0"},
    {"turns", "turns", "it takes turns on the GPU", OptionKind::flag, "off"},
    {"context", "context", "tokens one conversation may have", OptionKind::integer, "100"},
};

std::atomic<int> engines = 0;

std::filesystem::path path(std::string_view s) { return std::u8string(s.begin(), s.end()); }

const std::filesystem::path gpu_folder = TEST_GPU;

Result<Device> start_gpu(Host* host) {
    std::string word;
    std::ifstream(gpu_folder / TEST_MAKER) >> word;
    if (word == "none") return fail("there is no GPU of " TEST_MAKER);
    host->log(Host::Level::info, "gpu " TEST_MAKER);
    return Device{.arch = "1", .name = "a folder"};
}

Result<Memory> memory() {
    Memory m;
    std::ifstream in(gpu_folder / TEST_MAKER);
    if (!(in >> m.most >> m.gpu >> m.ram >> m.one >> m.mapped >> m.commit)) return fail("not known");
    for (const auto& file : std::filesystem::directory_iterator(gpu_folder)) {
        if (file.path().extension() != ".uses") continue;
        std::string maker;
        uint64_t gpu = 0, pinned = 0;
        std::ifstream(file.path()) >> maker >> gpu >> pinned;
        if (maker == TEST_MAKER) (m.one ? m.ram : m.gpu) -= gpu;
        m.ram -= pinned, m.mapped -= pinned, m.commit -= gpu + pinned;
    }
    return m;
}

Result<Gpu::Held> held() {
    Gpu::Held h{.process = std::string_view(TEST_MAKER) == "amd"};
    for (const auto& file : std::filesystem::directory_iterator(gpu_folder)) {
        std::string maker, name;
        uint64_t gpu = 0, pinned = 0;
        if (file.path().extension() == ".uses") std::ifstream(file.path()) >> maker >> gpu >> pinned >> name;
        if (maker == TEST_MAKER && (h.process || name == TEST_NAME)) h.memory.gpu += gpu, h.memory.mapped += pinned;
    }
    return h;
}

constexpr Gpu kGpu{.maker = TEST_MAKER, .start = start_gpu, .memory = memory, .held = held};

class TestFront final : public Front {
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
    Facts facts_{.model_id = "test", .vocab = 1, .max_context = 1000};
};

class TestEngine final : public Engine {
public:
    TestEngine(std::string name, const Need& need, Turns* turns, Host* host)
        : name_(std::move(name)), uses_(gpu_folder / (name_ + ".uses")), turns_(turns), host_(host) {
        std::ofstream(uses_) << TEST_MAKER << ' ' << need.device_fixed << ' ' << need.pinned << ' ' << TEST_NAME;
        if (turns_) thread_ = std::thread([this] { work(); });
    }
    ~TestEngine() override {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        quit_ = true;
        if (thread_.joinable()) thread_.join();
        std::filesystem::remove(uses_);
        --engines;
    }
    Result<uint64_t> submit(const Request&, Sink*) override { return fail("no"); }
    void cancel(uint64_t) override {}
    Status status() const override { return {}; }
    std::string extras() const override { return "\"" + name_ + "\""; }

private:
    void work() {
        while (!quit_) {
            Turn turn(turns_);
            host_->log(Host::Level::info, "begins");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            host_->log(Host::Level::info, "ends");
        }
    }

    const std::string name_;
    const std::filesystem::path uses_;
    Turns* const turns_;
    Host* const host_;
    std::atomic<bool> quit_ = false;
    std::thread thread_;
};

Result<Model> probe(std::string_view folder) {
    if (!std::filesystem::exists(path(folder) / "model")) return fail("there is no file 'model'");
    return Model{"test", 1000};
}

Result<std::unique_ptr<Front>> front(const Start& start) {
    if (const auto m = probe(start.folder); !m) return std::unexpected(m.error());
    return std::make_unique<TestFront>();
}

Result<Need> plan(const Start& start) {
    if (std::filesystem::exists(path(start.folder) / "impossible")) return fail("the options do not fit together");
    if (std::filesystem::exists(path(start.folder) / "full")) return fail(Fault::busy, "the memory is full");
    Need n;
    n.device_fixed = static_cast<uint64_t>(start.options->integer("mib")) << 20;
    n.context = static_cast<int32_t>(start.options->integer("context"));
    n.slots = 1;
    n.pinned = static_cast<uint64_t>(start.options->integer("pinned-mib")) << 20;
    n.abilities.turns = start.options->flag("turns");
    if (start.freed) n.detail = std::format("[{},{},{}]", start.freed->gpu, start.freed->mapped, start.freed->ram);
    return n;
}

Result<std::unique_ptr<Engine>> open(const Start& start) {
    if (!start.device || start.device->name != "a folder") return fail(Fault::broken, "its GPU is not started");
    if (start.options->flag("turns") != (start.turns != nullptr)) return fail(Fault::broken, "turns, but not as asked");
    if (engines.fetch_add(1) != 0) {
        --engines;
        return fail(Fault::broken, "two engines at once");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(start.options->integer("load-ms")));
    if (std::filesystem::exists(path(start.folder) / "broken")) {
        --engines;
        return fail(Fault::broken, "the file is broken");
    }
    const std::u8string name = path(start.folder).filename().u8string();
    return std::make_unique<TestEngine>(std::string(name.begin(), name.end()), *plan(start), start.turns, start.host);
}

const Kernel kernel = {
    .name = TEST_NAME, .version = "1.0.0", .commit = "", .options = kOptions, .gpu = &kGpu,
    .probe = probe, .front = front, .plan = plan, .open = open,
};

}  // namespace

NIBBLER_KERNEL(kernel)
