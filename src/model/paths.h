// paths.h - where the model files are: a models root (--models, or <exe dir>\..\models, the installed layout) or,
// without one, this machine's development folders. Header-only and standard library only, so nibbler.exe (also when
// it is built without the engine), nibbler-run.exe and the engine's defaults share it without linking a library.
#pragma once

#include <exception>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <system_error>

namespace fp4::model {

// This machine's folders: used when no models root is found (development, the tests). A release build
// (NIBBLER_RELEASE, tools/release/build-release.ps1) has none: it always expects <exe dir>\..\models or --models.
#ifndef NIBBLER_RELEASE
inline constexpr bool kDevFolders = true;
inline constexpr const char* kDevModelDir = "<models>/RadixArk-Qwen4-35B-A3B-NVFP4";
inline constexpr const char* kDevDrafterDir = "<models>/RadixArk-Qwen4-35B-A3B-Dflash2";
inline constexpr const char* kDevW4File = "<models>/w4-own-20261209-full/dense-nvfp4.safetensors";
#else
inline constexpr bool kDevFolders = false;
inline constexpr const char* kDevModelDir = "";
inline constexpr const char* kDevDrafterDir = "";
inline constexpr const char* kDevW4File = "";
#endif

// A models root: qwen4-nvfp4\ (the checkpoint), dflash2\ (the DFlash 2 drafter) and w4\dense-nvfp4.safetensors (our
// dense_w4 side file). The side file needs a folder of its own: the loader reads every *.safetensors of a folder.
inline constexpr const char* kRootModel = "qwen4-nvfp4";
inline constexpr const char* kRootDrafter = "dflash2";
inline constexpr const char* kRootW4Dir = "w4";
inline constexpr const char* kW4Name = "dense-nvfp4.safetensors";
inline constexpr int kShards = 11;   // model-00001-of-00011.safetensors .. model-00011-of-00011.safetensors

// What the command line gave (empty: not given).
struct ModelFlags {
    std::string models, model_dir, drafter_dir, w4_file;
};

struct ModelPaths {
    std::string model_dir, drafter_dir, w4_file;
    std::string root;            // the models root the other paths come from; empty: the development folders
    bool root_found = false;     // root is <exe dir>\..\models (no --models)
    std::string exe_root;        // <exe dir>\..\models, for the messages
    bool model_flag = false, drafter_flag = false, w4_flag = false;   // given by --model-dir / --drafter-dir / --w4-file
};

// --models root first, then <exe_dir>\..\models if it is a folder, then the development folders; --model-dir,
// --drafter-dir and --w4-file override single paths.
inline ModelPaths find_models(const ModelFlags& f, const std::filesystem::path& exe_dir) {
    namespace fs = std::filesystem;
    ModelPaths p;
    try {   // path::string() throws for a folder name the ANSI code page cannot hold: then no root is found
        const fs::path beside = (exe_dir / ".." / "models").lexically_normal();   // (windows.h defines `near`)
        p.exe_root = beside.string();
        std::error_code ec;
        if (!f.models.empty()) p.root = fs::path(f.models).make_preferred().string();
        else if (!exe_dir.empty() && fs::is_directory(beside, ec)) p.root = p.exe_root, p.root_found = true;
    } catch (const std::exception&) {
        p.root.clear(), p.root_found = false;
    }
    // A release build has no development folders: the models folder next to the program is expected even when it is
    // not there, so the start error names it.
    if (!kDevFolders && p.root.empty() && !p.exe_root.empty()) p.root = p.exe_root, p.root_found = true;
    const fs::path r(p.root);
    const bool dev = p.root.empty();
    p.model_flag = !f.model_dir.empty(), p.drafter_flag = !f.drafter_dir.empty(), p.w4_flag = !f.w4_file.empty();
    p.model_dir = p.model_flag ? f.model_dir : dev ? kDevModelDir : (r / kRootModel).string();
    p.drafter_dir = p.drafter_flag ? f.drafter_dir : dev ? kDevDrafterDir : (r / kRootDrafter).string();
    p.w4_file = p.w4_flag ? f.w4_file : dev ? kDevW4File : (r / kRootW4Dir / kW4Name).string();
    return p;
}

// One line for the start log: where the model files come from.
inline std::string describe_models(const ModelPaths& p) {
    std::string s = p.root.empty()  ? std::format("this machine's development folders (no {})", p.exe_root)
                    : p.root_found ? std::format("{} (next to the program)", p.root)
                                   : std::format("{} (--models)", p.root);
    if (p.model_flag) s += ", checkpoint " + p.model_dir + " (--model-dir)";
    if (p.drafter_flag) s += ", drafter " + p.drafter_dir + " (--drafter-dir)";
    if (p.w4_flag) s += ", side file " + p.w4_file + " (--w4-file)";
    return s;
}

// The first file a start needs that is not there, as a message for the person starting the program ("" when all are
// there): always the tokenizer's two files; with weights also config.json and the 11 shards, and with drafter the
// drafter's two files. The dense_w4 side file is not checked: without it the engine runs, slower (core.cpp w4_open).
inline std::string missing_model_file(const ModelPaths& p, bool weights, bool drafter) {
    namespace fs = std::filesystem;
    auto where = [&](bool flag, const char* flag_name) -> std::string {
        if (flag) return std::format("  The folder was given with {}.\n", flag_name);
        if (p.root_found) return std::format("  It belongs in the models folder next to the program, {}.\n", p.root);
        if (!p.root.empty()) return std::format("  It belongs in the models folder given with --models, {}.\n", p.root);
        return std::format("  There is no models folder next to the program ({}), so this machine's development folder "
                           "was tried.\n", p.exe_root);
    };
    auto check = [&](const std::string& dir, std::string_view name, const char* what, const char* holds, bool flag,
                     const char* flag_name) -> std::string {
        std::error_code ec;
        const fs::path d = fs::path(dir).make_preferred();
        const bool no_dir = !fs::is_directory(d, ec);
        if (!no_dir && fs::is_regular_file(d / name, ec)) return {};
        std::string s = no_dir ? std::format("the {} folder is missing: {}\n", what, d.string())
                               : std::format("a model file is missing: {}\n", (d / name).string());
        s += std::format("  The {} folder {} must hold {}.\n", what, d.string(), holds);
        s += where(flag, flag_name);
        s += "  Run the Nibbler installer again to put the model files in place, or start the program with --models "
             "<folder>, the folder that holds qwen4-nvfp4\\, dflash2\\ and w4\\.\n";
        return s;
    };
    static constexpr const char* kMainHolds = "config.json, tiktoken.model, tokenizer_config.json and the 11 files "
                                              "model-00001-of-00011.safetensors .. model-00011-of-00011.safetensors";
    static constexpr const char* kDrafterHolds = "config.json and model.safetensors";
    for (const char* name : {"tiktoken.model", "tokenizer_config.json"})
        if (auto s = check(p.model_dir, name, "checkpoint", kMainHolds, p.model_flag, "--model-dir"); !s.empty()) return s;
    if (!weights) return {};
    if (auto s = check(p.model_dir, "config.json", "checkpoint", kMainHolds, p.model_flag, "--model-dir"); !s.empty())
        return s;
    for (int k = 1; k <= kShards; ++k) {
        const std::string name = std::format("model-{:05}-of-{:05}.safetensors", k, kShards);
        if (auto s = check(p.model_dir, name, "checkpoint", kMainHolds, p.model_flag, "--model-dir"); !s.empty()) return s;
    }
    if (drafter)
        for (const char* name : {"config.json", "model.safetensors"})
            if (auto s = check(p.drafter_dir, name, "drafter", kDrafterHolds, p.drafter_flag, "--drafter-dir"); !s.empty())
                return s;
    return {};
}

}  // namespace fp4::model
