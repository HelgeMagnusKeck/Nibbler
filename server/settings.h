// settings.h - what the user has set: the command line and the settings file, read with the same table of options.
#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "server/models/kernel_file.h"
#include "server/models/table.h"

namespace nibbler {

struct Settings {
    std::string host;                          // the address to listen on
    int port = 0;                              // 0: any free port
    std::string api_key;                       // empty: none is asked for
    std::vector<std::string> allowed_hosts;    // names in a Host header beside the computer's own
    std::vector<std::string> trusted_origins;  // web pages that may use the server
    std::string kernels;                       // the folder of the kernel files; empty: beside the program
    std::string store;                         // the folder for saved conversations; empty: the user's data folder
    std::string default_model;                 // its name; empty: the first
    bool unknown_model_fails = false;          // else a name nobody knows means the default model
    bool switch_on_request = true;
    bool load_at_start = true;                 // the default model, and those that are kept
    bool side_by_side = false;                 // several models may be loaded at once
    int free_ram_gib = 0;                      // system memory that must stay free when one is loaded beside others
    bool keep_display_on = true;               // while a model works, where its kernel does that
    bool image_fetch = true;                   // pictures and videos may be named by http(s) URL
    bool image_fetch_private = false;          // also on the local network
    int answer_room = -1;                      // tokens of a reply that thinking leaves for the answer; -1: a quarter
    int thinking_loop = 256;                   // equal tokens in a row that end a thinking; 0: never

    std::vector<models::ModelSettings> models;
    bool one_model = false;                    // it came from --model: the server ends when it cannot be loaded

    bool help = false, version = false, describe = false, plan = false;
};

// Reads the arguments behind the program's name, and the settings file if they name one; an argument wins over the
// file. "--name value" and "--name=value" are the same, "--name" alone means "on" and "--no-name" means "off". What the
// server does not know is an option of the model's kernel.
Result<Settings> read_settings(const std::vector<std::string>& arguments);

// The same from the text of a settings file alone. `name`: of the file, for the errors.
Result<Settings> read_settings_file(std::string_view text, std::string_view name);

// The text of --help: the server's options, then each kernel's.
std::string help(std::span<const std::shared_ptr<const models::KernelFile>> kernels);

}  // namespace nibbler
