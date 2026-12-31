// process.h - what the server needs of the operating system about itself: its arguments, its folders, the computer's
// names, and being told to stop.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace nibbler {

// The arguments behind the program's name, as UTF-8.
std::vector<std::string> arguments(int argc, char** argv);

// The folder the program is in; empty if the system does not say.
std::filesystem::path program_folder();

// The user's folder for what this program keeps: %LOCALAPPDATA%\Nibbler, or $XDG_DATA_HOME/nibbler
// (~/.local/share/nibbler). It need not exist.
std::filesystem::path data_folder();

// The names other computers and programs know this one by, with and without ".local".
std::vector<std::string> computer_names();

// Being asked to stop: Ctrl+C or a closed terminal; on Linux also SIGTERM; on Windows, which has no such signal, the
// event "Local\nibbler-stop-<process id>", for programs without the server's console. Make one early: from then on a
// request to stop is kept until wait() takes it. The second Ctrl+C ends a stop that hangs.
class StopRequest {
public:
    StopRequest();
    ~StopRequest();
    StopRequest(const StopRequest&) = delete;
    StopRequest& operator=(const StopRequest&) = delete;
    void wait();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nibbler
