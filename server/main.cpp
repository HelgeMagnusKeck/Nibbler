// main.cpp - the server program: reads the settings, finds a kernel for every model, answers requests, and ends when it
// is asked to.
#include <algorithm>
#include <cstdio>
#include <mutex>
#include <optional>

#include "sdk/json/builder.h"
#include "server/api/models.h"
#include "server/api/routes.h"
#include "server/process.h"
#include "server/settings.h"
#include "server/version.h"

namespace nibbler {

namespace {

using models::KernelFile;
using Kernels = std::vector<std::shared_ptr<const KernelFile>>;

void print(std::FILE* to, std::string_view text) { std::fwrite(text.data(), 1, text.size(), to); }

// The kernels' view of the server: their lines go to the log, stderr.
class Log final : public Host {
public:
    void log(Level level, std::string_view line) override {
        constexpr std::string_view kNames[] = {"", "warning: ", "error: "};
        if (line.ends_with('\n')) line.remove_suffix(1);
        const std::string text = std::format("{}{}\n", kNames[static_cast<int>(level)], line);
        std::lock_guard lock(mu_);
        print(stderr, text);
    }
    void info(std::string_view line) { log(Level::info, line); }
    std::string_view version() const override { return kVersion; }

private:
    std::mutex mu_;
};

// Every kernel file that loads. One that does not is reported and left out: it must not keep the others from working.
Kernels load_kernels(const std::string& folder, Log& log) {
    Kernels out;
    const auto path = folder.empty() ? program_folder() / "kernels" : std::filesystem::path(std::u8string(folder.begin(), folder.end()));
    for (const auto& file : models::kernel_files(path)) {
        auto kernel = KernelFile::load(file, log);
        if (kernel) out.push_back(std::move(*kernel));
        else log.log(Host::Level::warning, kernel.error().message);
    }
    return out;
}

// What the models would need, as JSON: an object for the one of --model, a list for those of a settings file.
std::string plan_json(const models::Table& table, bool one) {
    std::string s;
    json::Builder j(s);
    if (!one) j.begin_array();
    for (const models::ModelStatus& m : table.list()) {
        const Need& n = m.need;
        j.begin_object().member("model", m.id).member("kernel", m.kernel);
        if (!m.error.empty()) j.member("error", m.error);
        j.member("context", n.context).member("slots", n.slots).member("device_fixed", n.device_fixed);
        j.member("pool_min", n.pool_min).member("pool_want", n.pool_want).member("pool_per_token", n.pool_per_token);
        j.member("pinned", n.pinned).member("load_seconds", n.load_seconds);
        j.key("detail").raw(n.detail.empty() ? "{}" : n.detail).end_object();
    }
    if (!one) j.end_array();
    return s + "\n";
}

// The program's exit code, or why it cannot go on.
Result<int> run(Settings settings, Log& log) {
    const Kernels kernels = load_kernels(settings.kernels, log);
    if (settings.help) return print(stdout, help(kernels)), 0;
    if (settings.version) {
        print(stdout, std::format("nibbler {} (kernel interface {})\n", kVersion, NIB_API));
        for (const auto& k : kernels) print(stdout, std::format("{} {} {}\n", k->name(), k->version(), k->commit()));
        return 0;
    }
    if (settings.describe) return print(stdout, api::kernels_json(kernels) + "\n"), 0;
    if (kernels.empty()) return fail("there are no kernels: --kernels names the folder they are in");
    // From here on, so that a request to stop while a model loads ends the server as soon as it is loaded.
    StopRequest stop;

    if (settings.store.empty()) {
        const std::u8string folder = (data_folder() / "store").generic_u8string();
        settings.store.assign(folder.begin(), folder.end());
    }
    models::Table table({.models = settings.models, .default_model = settings.default_model, .store = settings.store,
                         .switch_on_request = settings.switch_on_request, .side_by_side = settings.side_by_side,
                         .free_ram = static_cast<uint64_t>(settings.free_ram_gib) << 30,
                         .display_may_sleep = !settings.keep_display_on,
                         .freed = settings.plan ? api::held_by_running_server(settings) : models::Holding{}},
                        kernels, log);
    if (!settings.default_model.empty() && !table.find(settings.default_model))
        return fail("there is no model '{}', which is to be the default", settings.default_model);
    // What is wrong with a model is in the log, from the table.
    const auto known = table.list();
    const bool wrong = std::ranges::any_of(known, [](const models::ModelStatus& m) { return !m.error.empty(); });
    if (settings.plan) return print(stdout, plan_json(table, settings.one_model)), wrong ? 1 : 0;
    if (settings.one_model && wrong) return 1;

    api::Service service(settings, table, log);
    const api::Guard guard(settings, computer_names());
    http::Config config;
    config.address = settings.host;
    config.port = static_cast<uint16_t>(settings.port);
    http::Server server(config);
    const auto handler = [&](http::Request& in, http::Response& out) { api::answer_request(service, guard, in, out); };
    for (const auto method : {http::Method::kGet, http::Method::kPost, http::Method::kDelete, http::Method::kOptions}) server.route(method, "/*", handler);
    // Before the model is loaded: an occupied port is found at once, and clients that come early wait for the model.
    if (!server.start()) return fail("{}", server.error());
    log.info(std::format("listening on http://{}:{}", settings.host, server.port()));
    if (settings.load_at_start) {
        // It may also not be loaded because somebody has unloaded it meanwhile: that is no failure.
        auto& model = table.default_model();
        if (!table.load(model, true) && settings.one_model && !table.status(model).error.empty()) return 1;
        if (settings.side_by_side)
            for (size_t i = 0; i < settings.models.size(); ++i)
                if (settings.models[i].keep) (void)table.load(*table.find(known[i].id), true);
    }
    log.info(std::format("nibbler {} is ready on http://{}:{} with {} model{}", kVersion, settings.host, server.port(),
                         settings.models.size(), settings.models.size() == 1 ? "" : "s"));
    stop.wait();
    log.info("stopping");
    service.stopping = true;
    table.end_waiting();
    server.stop();
    return 0;
}

}  // namespace
}  // namespace nibbler

int main(int argc, char** argv) {
    using namespace nibbler;
    Log log;
    auto settings = read_settings(arguments(argc, argv));
    const auto result = settings ? run(std::move(*settings), log) : Result<int>(std::unexpected(settings.error()));
    if (result) return *result;
    log.log(Host::Level::error, result.error().message);
    return 1;
}
