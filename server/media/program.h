// program.h - ffmpeg and ffprobe run as child processes, never linked: one program with its standard output read through
// a pipe while it runs, and the temporary file it reads. program_windows.cpp and program_linux.cpp. Text and paths are
// UTF-8 on both systems.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sdk/api/result.h"

namespace nibbler::media {

struct ProgramResult {
    int exit_code = -1;
    bool timed_out = false;
    bool stopped = false;   // the sink asked to stop, and the program was ended
    std::string errors;     // the last few KB of its standard error
};

// Gets each chunk of the standard output, on the caller's thread. False stops the program.
using OutputSink = std::function<bool(std::span<const uint8_t>)>;

// Runs `exe` (a full path) and returns when it has ended. Its arguments pass through no shell; its standard input is
// empty; it gets no window and none of the server's files; it ends when the server does, however that happens. The error
// says why it could not be started; what the program did itself is in the result. Any thread.
Result<ProgramResult> run_program(const std::string& exe, const std::vector<std::string>& args, const OutputSink& output,
                                  uint32_t timeout_ms);

// The full path of a program ("ffmpeg"; ".exe" is added on Windows) in the folders of PATH, never in the current one.
// Empty: not there.
std::string find_program(std::string_view name);

// A file in the system's folder for temporary files that only this user can read. It goes when this object does.
class TempFile {
public:
    TempFile() = default;
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    ~TempFile();
    // Creates the file with these bytes. Once per object.
    Result<> write(std::span<const uint8_t> bytes);
    const std::string& path() const noexcept { return path_; }   // empty before write()

private:
    std::string path_;
};

}  // namespace nibbler::media
