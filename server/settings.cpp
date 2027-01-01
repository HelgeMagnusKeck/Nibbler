// settings.cpp - the server's options, read from the command line and from the settings file (settings.h).
#include "server/settings.h"

#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>

#include "sdk/json/json.h"

namespace nibbler {

namespace {

constexpr Option kOptions[] = {
    {"host", "host", "the address to listen on; 0.0.0.0 for the whole network", OptionKind::text, "127.0.0.1"},
    {"port", "port", "the port to listen on; 0 takes a free one", OptionKind::integer, "8080"},
    {"api-key", "apiKey", "requests must carry this key as a bearer token", OptionKind::text},
    {"allowed-host", "allowedHosts", "a name clients may use for this computer; may be given several times", OptionKind::text},
    {"trusted-origin", "trustedOrigins", "a web page that may use the server, or *; may be given several times", OptionKind::text},
    {"kernels", "kernels", "the folder of the kernel files (kernels, beside the program)", OptionKind::path},
    {"store", "store", "the folder for saved conversations (in the user's data folder)", OptionKind::path},
    {"default-model", "defaultModel", "the model for requests that name none (the first)", OptionKind::text},
    {"unknown-model", "unknownModel", "what a request with an unknown model name gets: the default model, or an error",
     OptionKind::choice, "default", "default|error"},
    {"switch-on-request", "switchOnRequest", "a request for a model that is not loaded loads it", OptionKind::flag, "on"},
    {"load-at-start", "loadAtStart", "load the default model when the server starts", OptionKind::flag, "on"},
    {"side-by-side", "sideBySide", "keep models loaded beside each other where the memory holds them", OptionKind::flag, "off"},
    {"free-ram-gib", "freeRamGib", "GiB of system memory that must stay free then", OptionKind::integer, "8"},
    {"keep-display-on", "keepDisplayOn", "keep the display on while a model works", OptionKind::flag, "on"},
    {"image-fetch", "imageFetch", "get pictures and videos that a request names by URL", OptionKind::flag, "on"},
    {"image-fetch-private", "imageFetchPrivate", "also from addresses of the local network", OptionKind::flag, "off"},
    {"answer-room", "answerRoom", "tokens of a reply that thinking must leave for the answer; -1: a quarter of them",
     OptionKind::integer, "-1"},
    {"thinking-loop", "thinkingLoop", "equal tokens in a row that end a thinking; 0: never", OptionKind::integer, "256"},
};

// Only on the command line.
struct Argument {
    std::string_view name, value, help;
};
constexpr Argument kArguments[] = {
    {"model", "<folder>", "serve this one model; the options of its kernel can follow"},
    {"alias", "<name>", "its name for the clients (the kernel's name for it)"},
    {"kernel", "<name>", "the kernel to use, when several can load it"},
    {"settings", "<file>", "read the options and a list of models from this file"},
    {"plan", "", "print what each model would need, as JSON, and end"},
    {"describe", "", "print the kernels and their options, as JSON, and end"},
    {"version", "", "print the versions of the server and its kernels, and end"},
    {"help", "", "print this, and end"},
};

template <class T, size_t N>
const T* find(const T (&table)[N], std::string_view name) {
    for (const T& o : table)
        if (o.name == name) return &o;
    return nullptr;
}

bool is_list(std::string_view option) { return option == "allowed-host" || option == "trusted-origin"; }

struct Reader {
    Settings s;
    Options options{kOptions};

    Result<> set(std::string_view name, std::string_view value) {
        if (name == "allowed-host") s.allowed_hosts.emplace_back(value);
        else if (name == "trusted-origin") s.trusted_origins.emplace_back(value);
        else return options.set(name, value);
        return {};
    }
    // Once everything is set.
    Result<Settings> finish() {
        const auto whole = [&](std::string_view name, int64_t low, int64_t high, int& to) -> Result<> {
            const int64_t v = options.integer(name);
            if (v < low || v > high) return fail("{} takes a number from {} to {}, not {}", name, low, high, v);
            to = static_cast<int>(v);
            return {};
        };
        NIBBLER_TRY(whole("port", 0, 65535, s.port));
        NIBBLER_TRY(whole("answer-room", -1, INT32_MAX, s.answer_room));
        NIBBLER_TRY(whole("thinking-loop", 0, INT32_MAX, s.thinking_loop));
        NIBBLER_TRY(whole("free-ram-gib", 0, 1 << 20, s.free_ram_gib));
        s.host = options.text("host");
        s.api_key = options.text("api-key");
        s.kernels = options.text("kernels");
        s.store = options.text("store");
        s.default_model = options.text("default-model");
        s.unknown_model_fails = options.text("unknown-model") == "error";
        s.switch_on_request = options.flag("switch-on-request");
        s.load_at_start = options.flag("load-at-start");
        s.side_by_side = options.flag("side-by-side");
        s.keep_display_on = options.flag("keep-display-on");
        s.image_fetch = options.flag("image-fetch");
        s.image_fetch_private = options.flag("image-fetch-private");
        return std::move(s);
    }
};

// A value of the file as the text it would be on the command line.
Result<std::string> text_of(const json::Value& v, std::string_view key) {
    if (v.is_string()) return std::string(v.as_string());
    if (v.is_bool()) return std::string(v.as_bool() ? "on" : "off");
    if (v.is_number()) {
        std::string s;
        json::dump(v, s);
        return s;
    }
    return fail("'{}' must be a text, a number, true or false", key);
}

Result<models::ModelSettings> read_model(const json::Value& v) {
    if (!v.is_object()) return fail("a model must be an object with at least 'dir'");
    models::ModelSettings m;
    for (const json::Member& e : v.members()) {
        if (e.value.is_null()) continue;
        if (e.key == "options") {
            if (!e.value.is_object()) return fail("'options' must be an object");
            for (const json::Member& o : e.value.members()) {
                if (o.value.is_null()) continue;
                auto t = text_of(o.value, o.key);
                if (!t) return std::unexpected(t.error());
                m.options.emplace_back(o.key, std::move(*t));
            }
            continue;
        }
        if (e.key == "keepLoaded") {
            if (!e.value.is_bool()) return fail("'keepLoaded' must be true or false");
            m.keep = e.value.as_bool();
            continue;
        }
        if (e.key == "unloadAfterS") {
            const int64_t s = e.value.is_number() ? e.value.as_int64() : -1;
            if (s < 0 || s > INT32_MAX) return fail("'unloadAfterS' must be a number of seconds; 0: never");
            m.unload_after_s = static_cast<int>(s);
            continue;
        }
        std::string* to = e.key == "name" ? &m.id : e.key == "dir" ? &m.folder : e.key == "kernel" ? &m.kernel : nullptr;
        if (!to) return fail("a model has no setting '{}'", e.key);
        if (!e.value.is_string()) return fail("'{}' must be a text", e.key);
        *to = e.value.as_string();
    }
    if (m.folder.empty()) return fail("a model needs 'dir', its folder");
    return m;
}

Result<> read_file_into(Reader& r, std::string_view text) {
    json::Document doc;
    if (text.starts_with("\xEF\xBB\xBF")) text.remove_prefix(3);   // editors on Windows put it there
    if (!doc.parse(text)) {
        const json::Position at = json::locate(text, doc.error().offset);
        return fail("{} (line {}, column {})", json::message(doc.error().code), at.line, at.column);
    }
    if (!doc.root().is_object()) return fail("it must hold one JSON object");
    for (const json::Member& m : doc.root().members()) {
        if (m.value.is_null()) continue;
        if (m.key == "models") {
            if (!m.value.is_array()) return fail("'models' must be a list");
            for (const json::Value& v : m.value.items()) {
                auto model = read_model(v);
                if (!model) return std::unexpected(model.error());
                for (const auto& other : r.s.models)
                    if (!model->id.empty() && other.id == model->id) return fail("two models have the name '{}'", model->id);
                r.s.models.push_back(std::move(*model));
            }
            continue;
        }
        const Option* o = nullptr;
        for (const Option& k : kOptions)
            if (k.key == m.key) o = &k;
        if (!o) return fail("there is no setting '{}'", m.key);
        if (is_list(o->name)) {
            if (!m.value.is_array()) return fail("'{}' must be a list of texts", m.key);
            for (const json::Value& v : m.value.items()) {
                if (!v.is_string()) return fail("'{}' must be a list of texts", m.key);
                NIBBLER_TRY(r.set(o->name, v.as_string()));
            }
            continue;
        }
        const auto t = text_of(m.value, m.key);
        if (!t) return std::unexpected(t.error());
        NIBBLER_TRY(r.set(o->name, *t));
    }
    return {};
}

Result<std::string> read_text(const std::string& name) {
    std::ifstream in(std::filesystem::path(std::u8string(name.begin(), name.end())), std::ios::binary);
    if (!in) return fail("the settings file {} cannot be opened", name);
    return std::string(std::istreambuf_iterator<char>(in), {});
}

std::string row(std::string_view name, std::string_view value, std::string_view text) {
    const std::string left = std::format("  --{}{}{}", name, value.empty() ? "" : " ", value);
    return std::format("{:<30}{}{}\n", left, left.size() >= 30 ? "\n" + std::string(30, ' ') : "", text);
}

std::string rows(std::span<const Option> options) {
    std::string s;
    for (const Option& o : options) {
        std::string_view value;
        switch (o.kind) {
        case OptionKind::flag: value = "on|off"; break;
        case OptionKind::integer:
        case OptionKind::real: value = "<number>"; break;
        case OptionKind::text: value = "<text>"; break;
        case OptionKind::path: value = "<path>"; break;
        case OptionKind::choice: value = o.choices; break;
        }
        std::string text(o.help);
        if (!o.def.empty()) text += std::format(" ({})", o.def);
        if (!o.section.empty()) text += std::format(" [only with {}]", o.section);
        if (o.changes_output) text += " [changes replies]";
        s += row(o.name, value, text);
    }
    return s;
}

}  // namespace

Result<Settings> read_settings_file(std::string_view text, std::string_view name) {
    Reader r;
    if (auto e = read_file_into(r, text); !e) return fail("the settings file {}: {}", name, e.error().message);
    auto s = r.finish();
    if (!s) return fail("the settings file {}: {}", name, s.error().message);
    return s;
}

Result<Settings> read_settings(const std::vector<std::string>& argv) {
    struct Given {
        std::string name, value;
    };
    std::vector<Given> own;
    std::string file;
    models::ModelSettings model;
    bool one = false;
    Reader r;
    for (size_t i = 0; i < argv.size(); ++i) {
        std::string_view a = argv[i];
        if (!a.starts_with("--") || a.size() < 3) return fail("'{}' is not an option: options start with --", a);
        a.remove_prefix(2);
        const size_t eq = a.find('=');
        std::string name(a.substr(0, eq));
        bool has_value = eq != a.npos;
        std::string value(has_value ? a.substr(eq + 1) : std::string_view());
        const Argument* argument = find(kArguments, name);
        if (argument && argument->value.empty()) {
            if (has_value) return fail("--{} takes no value", name);
            (name == "help" ? r.s.help : name == "version" ? r.s.version : name == "describe" ? r.s.describe : r.s.plan) = true;
            continue;
        }
        // What does not look like an option is the value of the one before it.
        if (!has_value && i + 1 < argv.size() && !argv[i + 1].starts_with("--")) value = argv[++i], has_value = true;
        const Option* option = find(kOptions, name);
        if (!has_value) {
            if (argument || (option && option->kind != OptionKind::flag)) return fail("--{} needs a value", name);
            value = "on";
            if (!option && name.starts_with("no-")) name.erase(0, 3), value = "off", option = find(kOptions, name);
        }
        if (name == "settings") file = value;
        else if (name == "model") model.folder = value, one = true;
        else if (name == "alias") model.id = value;
        else if (name == "kernel") model.kernel = value;
        else if (option) own.push_back({name, value});
        else model.options.emplace_back(name, value);
    }
    if (r.s.help || r.s.version || r.s.describe) {   // with whatever else stands there; only the kernels' folder matters
        for (const Given& g : own)
            if (g.name == "kernels") r.s.kernels = g.value;
        return std::move(r.s);
    }
    if (!file.empty()) {
        if (one) return fail("--model and --settings exclude each other: the settings file lists the models");
        if (!model.options.empty())
            return fail("the server has no option --{}; with --settings the options of a kernel stand in the file, with its model",
                        model.options.front().first);
        if (!model.id.empty() || !model.kernel.empty()) return fail("--alias and --kernel go with --model");
        const auto text = read_text(file);
        if (!text) return std::unexpected(text.error());
        if (auto e = read_file_into(r, *text); !e) return fail("the settings file {}: {}", file, e.error().message);
        if (r.s.models.empty()) return fail("the settings file {} lists no models", file);
    } else if (one) {
        r.s.one_model = true;
        r.s.models.push_back(std::move(model));
    } else {
        return fail("--model names the folder of the model to serve, --settings a file with several (--help lists the options)");
    }
    // A list on the command line takes the place of the file's.
    for (const Given& g : own) {
        if (g.name == "allowed-host") r.s.allowed_hosts.clear();
        if (g.name == "trusted-origin") r.s.trusted_origins.clear();
    }
    for (const Given& g : own)
        if (auto e = r.set(g.name, g.value); !e) return fail("--{}: {}", g.name, e.error().message);
    return r.finish();
}

std::string help(std::span<const std::shared_ptr<const models::KernelFile>> kernels) {
    std::string s = "nibbler --model <folder> [options]\nnibbler --settings <file> [options]\n\n";
    for (const Argument& a : kArguments) s += row(a.name, a.value, a.help);
    s += "\nServer:\n" + rows(kOptions);
    for (const auto& k : kernels)
        s += std::format("\nKernel {} {}:\n{}", k->name(), k->version(), k->options().empty() ? "  no options\n" : rows(k->options()));
    return s;
}

}  // namespace nibbler
