// settings.h - the options of the full fake kernel, checked and in the form the front, the plan and the engine use.
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "sdk/api/kernel.h"

namespace fake_full {

struct Settings {
    int32_t context = 0, slots = 0;
    double round_ms = 0, load_ms = 0;
    std::string load_fail;            // not empty: open() fails with this sentence
    uint64_t memory = 0;              // bytes plan() claims
    bool shout = false;
    std::string_view effort;          // for a request that names none
    bool opens_thinking = false;      // the prompt leaves it to the model
    std::string system;               // the text of the file --system-file names
    nibbler::Abilities abilities;     // all but those in --without

    // What the conversation cache takes: this many bytes for a token, and room for this many full conversations when
    // the server leaves the size to the kernel.
    static constexpr uint64_t kBytesPerToken = sizeof(int32_t), kConversations = 16;
    uint64_t pool_min() const { return static_cast<uint64_t>(context) * kBytesPerToken; }
    uint64_t pool_want() const { return pool_min() * kConversations; }
};

// The table the server reads the command line with.
std::span<const nibbler::Option> option_table();

// Whether the folder holds this model; reads config.json.
nibbler::Result<nibbler::Model> read_model(std::string_view folder);

// The settings of a start. An error says which of them is impossible.
nibbler::Result<Settings> read_settings(const nibbler::Start& start);

// Calls f(name, on) for every ability, with the name --without knows it by.
template <class F>
void for_each_ability(nibbler::Abilities& a, F&& f) {
    f("ends_thinking", a.ends_thinking), f("grammar", a.grammar), f("logprobs", a.logprobs), f("one_call", a.one_call);
    f("routes", a.routes), f("trim", a.trim), f("pictures", a.pictures), f("videos", a.videos), f("tools", a.tools);
}

// The interface has paths in UTF-8.
std::filesystem::path path_of(std::string_view utf8);

}  // namespace fake_full
