// process.cpp - ffmpeg and ffprobe run as child processes (never linked): standard output read through a pipe while
// the program runs, standard error kept for the error message, a time limit, and a job object so that a child never
// outlives the server. Also the PATH lookup, temporary files and the reader of the PPM / PAM frames ffmpeg writes.
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cstdlib>
extern char** environ;
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <thread>

#include "src/media/internal.h"

namespace fp4::media::detail {

#ifdef _WIN32
std::wstring widen(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    std::wstring w(size_t(std::max(n, 0)), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
    return w;
}

std::string narrow(std::wstring_view w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(size_t(std::max(n, 0)), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

namespace {

// The PATH directories only (SearchPath would also look in the current directory).
std::wstring find_on_path(const wchar_t* name) {
    const DWORD n = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    if (n == 0) return {};
    std::wstring path(n, L'\0');
    path.resize(GetEnvironmentVariableW(L"PATH", path.data(), n));
    size_t pos = 0;
    while (pos <= path.size()) {
        size_t end = path.find(L';', pos);
        if (end == std::wstring::npos) end = path.size();
        std::wstring dir = path.substr(pos, end - pos);
        if (dir.size() >= 2 && dir.front() == L'"' && dir.back() == L'"') dir = dir.substr(1, dir.size() - 2);
        if (!dir.empty()) {
            if (dir.back() != L'\\' && dir.back() != L'/') dir += L'\\';
            const std::wstring full = dir + name;
            const DWORD attr = GetFileAttributesW(full.c_str());
            if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) return full;
        }
        pos = end + 1;
    }
    return {};
}

// One argument as CommandLineToArgvW reads it back.
void append_quoted(std::wstring& cmd, const std::wstring& arg) {
    if (!cmd.empty()) cmd += L' ';
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        cmd += arg;
        return;
    }
    cmd += L'"';
    size_t backslashes = 0;
    for (const wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        if (c == L'"') cmd.append(backslashes * 2 + 1, L'\\');
        else cmd.append(backslashes, L'\\');
        backslashes = 0;
        cmd += c;
    }
    cmd.append(backslashes * 2, L'\\');
    cmd += L'"';
}

struct Handle {
    HANDLE h = nullptr;
    Handle() = default;
    explicit Handle(HANDLE v) : h(v == INVALID_HANDLE_VALUE ? nullptr : v) {}
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { reset(); }
    void reset() {
        if (h) CloseHandle(h);
        h = nullptr;
    }
};

std::string win_error(DWORD code) {
    wchar_t* buf = nullptr;
    FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                   nullptr, code, 0, reinterpret_cast<wchar_t*>(&buf), 0, nullptr);
    std::string s = buf ? narrow(buf) : std::string("error ") + std::to_string(code);
    if (buf) LocalFree(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == '.')) s.pop_back();
    return s;
}

}  // namespace

const std::wstring& ffmpeg_exe() {
    static const std::wstring path = find_on_path(L"ffmpeg.exe");
    return path;
}

const std::wstring& ffprobe_exe() {
    static const std::wstring path = find_on_path(L"ffprobe.exe");
    return path;
}

Result<ProgramResult> run_program(const std::wstring& exe, const std::vector<std::wstring>& args,
                                  const OutputSink& on_output, uint32_t timeout_ms) {
    std::wstring cmd;
    append_quoted(cmd, exe);
    for (const auto& a : args) append_quoted(cmd, a);
    if (cmd.size() >= 32000) return fail("command line of {} characters is too long", cmd.size());

    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE out_r = nullptr, out_w = nullptr, err_r = nullptr, err_w = nullptr;
    if (!CreatePipe(&out_r, &out_w, &sa, 1 << 20)) return fail("CreatePipe: {}", win_error(GetLastError()));
    Handle out_read(out_r), out_write(out_w);
    if (!CreatePipe(&err_r, &err_w, &sa, 0)) return fail("CreatePipe: {}", win_error(GetLastError()));
    Handle err_read(err_r), err_write(err_w);
    SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0);
    Handle nul(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr));
    if (!nul.h) return fail("opening NUL: {}", win_error(GetLastError()));

    // Exactly these three handles go to the child, whatever else this process has open as inheritable.
    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    std::vector<uint8_t> attr_buf(attr_size);
    auto* attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
    if (!InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size))
        return fail("InitializeProcThreadAttributeList: {}", win_error(GetLastError()));
    HANDLE inherit[3] = {nul.h, out_w, err_w};
    if (!UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof inherit, nullptr,
                                   nullptr)) {
        DeleteProcThreadAttributeList(attrs);
        return fail("UpdateProcThreadAttribute: {}", win_error(GetLastError()));
    }
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = nul.h;
    si.StartupInfo.hStdOutput = out_w;
    si.StartupInfo.hStdError = err_w;
    si.lpAttributeList = attrs;

    Handle job(CreateJobObjectW(nullptr, nullptr));
    if (!job.h) {
        DeleteProcThreadAttributeList(attrs);
        return fail("CreateJobObject: {}", win_error(GetLastError()));
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job.h, JobObjectExtendedLimitInformation, &limits, sizeof limits);

    PROCESS_INFORMATION pi{};
    const BOOL created = CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE,
                                        CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                        nullptr, &si.StartupInfo, &pi);
    const DWORD create_error = GetLastError();
    DeleteProcThreadAttributeList(attrs);
    out_write.reset();   // the child holds its own copies; EOF comes when it exits
    err_write.reset();
    nul.reset();
    if (!created) return fail("starting {}: {}", narrow(exe), win_error(create_error));
    Handle process(pi.hProcess), thread(pi.hThread);
    AssignProcessToJobObject(job.h, pi.hProcess);
    ResumeThread(pi.hThread);

    ProgramResult result;
    std::atomic<bool> timed_out{false};
    Handle done(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    std::thread err_thread, watchdog;
    try {
        err_thread = std::thread([&] {
            char buf[4096];
            DWORD n = 0;
            while (ReadFile(err_r, buf, sizeof buf, &n, nullptr) && n > 0) {
                result.errors.append(buf, n);
                if (result.errors.size() > 16384) result.errors.erase(0, result.errors.size() - 8192);
            }
        });
        watchdog = std::thread([&] {
            HANDLE waits[2] = {pi.hProcess, done.h};
            if (WaitForMultipleObjects(2, waits, FALSE, timeout_ms) == WAIT_TIMEOUT) {
                timed_out = true;
                TerminateProcess(pi.hProcess, 1);
            }
        });
    } catch (...) {
        TerminateProcess(pi.hProcess, 1);
        if (err_thread.joinable()) err_thread.join();
        return fail("could not start a thread for {}", narrow(exe));
    }

    std::vector<uint8_t> buf(size_t(1) << 20);
    for (;;) {
        DWORD n = 0;
        if (!ReadFile(out_r, buf.data(), DWORD(buf.size()), &n, nullptr) || n == 0) break;
        if (!result.stopped && !on_output(std::span<const uint8_t>(buf.data(), n))) {
            result.stopped = true;
            TerminateProcess(pi.hProcess, 1);
        }
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    SetEvent(done.h);
    watchdog.join();
    err_thread.join();
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    result.exit_code = int(code);
    result.timed_out = timed_out;
    return result;
}

TempFile::~TempFile() {
    if (!path_.empty()) DeleteFileW(path_.c_str());
}

Result<void> TempFile::write(std::span<const uint8_t> bytes) {
    wchar_t dir[MAX_PATH + 1];
    const DWORD n = GetTempPathW(MAX_PATH + 1, dir);
    if (n == 0 || n > MAX_PATH) return fail("no temporary folder: {}", win_error(GetLastError()));
    wchar_t name[MAX_PATH + 1];
    if (!GetTempFileNameW(dir, L"nbm", 0, name)) return fail("GetTempFileName: {}", win_error(GetLastError()));
    path_ = name;   // created (empty) by GetTempFileName: delete it from now on
    Handle f(CreateFileW(name, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY, nullptr));
    if (!f.h) return fail("creating {}: {}", narrow(path_), win_error(GetLastError()));
    size_t done = 0;
    while (done < bytes.size()) {
        const DWORD chunk = DWORD(std::min<size_t>(bytes.size() - done, size_t(1) << 30));
        DWORD wrote = 0;
        if (!WriteFile(f.h, bytes.data() + done, chunk, &wrote, nullptr) || wrote == 0)
            return fail("writing {}: {}", narrow(path_), win_error(GetLastError()));
        done += wrote;
    }
    return {};
}

#else
// Linux: wchar_t is UTF-32; the interfaces keep the wide strings of the Windows code and narrow them to UTF-8 for
// the system calls.
std::wstring widen(std::string_view s) {
    std::wstring w;
    w.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        const int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (n == 0 || i + n > s.size()) {
            w += L'�';
            ++i;
            continue;
        }
        char32_t v = n == 1 ? c : n == 2 ? (c & 0x1F) : n == 3 ? (c & 0x0F) : (c & 0x07);
        for (int k = 1; k < n; ++k) v = (v << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        w += static_cast<wchar_t>(v);
        i += n;
    }
    return w;
}

std::string narrow(std::wstring_view w) {
    std::string s;
    s.reserve(w.size());
    for (const wchar_t wc : w) {
        const auto v = static_cast<char32_t>(wc);
        if (v < 0x80) {
            s += static_cast<char>(v);
        } else if (v < 0x800) {
            s += static_cast<char>(0xC0 | (v >> 6));
            s += static_cast<char>(0x80 | (v & 0x3F));
        } else if (v < 0x10000) {
            s += static_cast<char>(0xE0 | (v >> 12));
            s += static_cast<char>(0x80 | ((v >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (v & 0x3F));
        } else {
            s += static_cast<char>(0xF0 | (v >> 18));
            s += static_cast<char>(0x80 | ((v >> 12) & 0x3F));
            s += static_cast<char>(0x80 | ((v >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (v & 0x3F));
        }
    }
    return s;
}

namespace {

// The PATH directories only.
std::wstring find_on_path(const char* name) {
    const char* path = std::getenv("PATH");
    if (path == nullptr) return {};
    const std::string_view p(path);
    size_t pos = 0;
    while (pos <= p.size()) {
        size_t end = p.find(':', pos);
        if (end == std::string_view::npos) end = p.size();
        std::string dir(p.substr(pos, end - pos));
        if (!dir.empty()) {
            if (dir.back() != '/') dir += '/';
            const std::string full = dir + name;
            struct stat st{};
            if (stat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode) && access(full.c_str(), X_OK) == 0)
                return widen(full);
        }
        pos = end + 1;
    }
    return {};
}

}  // namespace

const std::wstring& ffmpeg_exe() {
    static const std::wstring path = find_on_path("ffmpeg");
    return path;
}

const std::wstring& ffprobe_exe() {
    static const std::wstring path = find_on_path("ffprobe");
    return path;
}

// posix_spawn with stdin from /dev/null, stdout and stderr through pipes, a time limit, and the child killed when it
// runs too long or when its output is no longer wanted. (Windows' job object also kills the child when the server
// dies; on Linux the server's container ends with it.)
Result<ProgramResult> run_program(const std::wstring& exe, const std::vector<std::wstring>& args,
                                  const OutputSink& on_output, uint32_t timeout_ms) {
    const std::string exe8 = narrow(exe);
    std::vector<std::string> argv8;
    argv8.push_back(exe8);
    for (const auto& a : args) argv8.push_back(narrow(a));
    std::vector<char*> argv;
    for (auto& a : argv8) argv.push_back(a.data());
    argv.push_back(nullptr);

    int out[2], err[2];
    if (pipe2(out, O_CLOEXEC) != 0) return fail("pipe: errno {}", errno);
    if (pipe2(err, O_CLOEXEC) != 0) {
        ::close(out[0]), ::close(out[1]);
        return fail("pipe: errno {}", errno);
    }
    fcntl(out[0], F_SETPIPE_SZ, 1 << 20);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, out[1], 1);
    posix_spawn_file_actions_adddup2(&fa, err[1], 2);
    pid_t pid = -1;
    const int spawned = posix_spawn(&pid, exe8.c_str(), &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    ::close(out[1]);   // the child holds its own copies; EOF comes when it exits
    ::close(err[1]);
    if (spawned != 0) {
        ::close(out[0]), ::close(err[0]);
        return fail("starting {}: errno {}", exe8, spawned);
    }

    ProgramResult result;
    bool timed_out = false;
    const auto start = std::chrono::steady_clock::now();
    std::vector<uint8_t> buf(size_t(1) << 20);
    bool out_open = true, err_open = true;
    while (out_open || err_open) {
        pollfd p[2] = {{out_open ? out[0] : -1, POLLIN, 0}, {err_open ? err[0] : -1, POLLIN, 0}};
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const int left = ms >= timeout_ms ? 0 : static_cast<int>(timeout_ms - ms);
        const int r = poll(p, 2, left);
        if (r < 0 && errno == EINTR) continue;
        if (r == 0 && !timed_out) {
            timed_out = true;
            kill(pid, SIGKILL);
            continue;
        }
        if (r < 0) break;
        if (p[0].revents) {
            const ssize_t n = ::read(out[0], buf.data(), buf.size());
            if (n <= 0) out_open = false;
            else if (!result.stopped && !on_output(std::span<const uint8_t>(buf.data(), size_t(n)))) {
                result.stopped = true;
                kill(pid, SIGKILL);
            }
        }
        if (p[1].revents) {
            char e[4096];
            const ssize_t n = ::read(err[0], e, sizeof e);
            if (n <= 0) err_open = false;
            else {
                result.errors.append(e, size_t(n));
                if (result.errors.size() > 16384) result.errors.erase(0, result.errors.size() - 8192);
            }
        }
    }
    ::close(out[0]), ::close(err[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    result.timed_out = timed_out;
    return result;
}

TempFile::~TempFile() {
    if (!path_.empty()) ::unlink(narrow(path_).c_str());
}

Result<void> TempFile::write(std::span<const uint8_t> bytes) {
    const char* tmp = std::getenv("TMPDIR");
    std::string name = std::string(tmp && *tmp ? tmp : "/tmp") + "/nbmXXXXXX";
    const int fd = mkstemp(name.data());
    if (fd < 0) return fail("no temporary file: errno {}", errno);
    path_ = widen(name);   // created (empty) by mkstemp: delete it from now on
    size_t done = 0;
    while (done < bytes.size()) {
        const ssize_t wrote = ::write(fd, bytes.data() + done, std::min<size_t>(bytes.size() - done, size_t(1) << 30));
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0) {
            ::close(fd);
            return fail("writing {}: errno {}", name, errno);
        }
        done += size_t(wrote);
    }
    ::close(fd);
    return {};
}

#endif

// --- NetpbmReader: "P6\n<w> <h>\n255\n" + rgb24 (ffmpeg's ppm) or "P7\nWIDTH w\nHEIGHT h\nDEPTH 4\nMAXVAL 255\n
// TUPLTYPE RGB_ALPHA\nENDHDR\n" + rgba (pam), one after the other.

namespace {

bool is_space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

bool header_done(const std::string& h) {
    if (h.size() < 2) return false;
    if (h[1] == '7') return h.size() >= 7 && h.ends_with("ENDHDR\n");
    // P6: four tokens, the last one ended by exactly the newest character
    if (!is_space(h.back()) || is_space(h[h.size() - 2])) return false;
    int tokens = 0;
    for (size_t i = 0; i < h.size(); ++i)
        if (!is_space(h[i]) && (i + 1 == h.size() || is_space(h[i + 1]))) ++tokens;
    return tokens == 4;
}

int to_int(std::string_view s) {
    int v = -1;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc() && r.ptr == s.data() + s.size() ? v : -1;
}

}  // namespace

bool NetpbmReader::parse_header() {
    std::vector<std::string_view> tok;
    const std::string_view h = header_;
    for (size_t i = 0; i < h.size();) {
        while (i < h.size() && is_space(h[i])) ++i;
        size_t j = i;
        while (j < h.size() && !is_space(h[j])) ++j;
        if (j > i) tok.push_back(h.substr(i, j - i));
        i = j;
    }
    int maxval = -1;
    if (tok.size() == 4 && tok[0] == "P6") {
        w_ = to_int(tok[1]);
        h_ = to_int(tok[2]);
        maxval = to_int(tok[3]);
        channels_ = 3;
    } else if (!tok.empty() && tok[0] == "P7") {
        channels_ = -1;
        for (size_t i = 1; i + 1 < tok.size(); ++i) {
            if (tok[i] == "WIDTH") w_ = to_int(tok[i + 1]);
            else if (tok[i] == "HEIGHT") h_ = to_int(tok[i + 1]);
            else if (tok[i] == "DEPTH") channels_ = to_int(tok[i + 1]);
            else if (tok[i] == "MAXVAL") maxval = to_int(tok[i + 1]);
        }
    } else {
        error_ = "not a PPM/PAM frame header";
        return false;
    }
    if (w_ <= 0 || h_ <= 0 || maxval != 255 || (channels_ != 3 && channels_ != 4)) {
        error_ = "unexpected frame header '" + header_.substr(0, 64) + "'";
        return false;
    }
    if (int64_t(w_) * h_ > max_pixels_) {
        error_ = "frame of " + std::to_string(w_) + "x" + std::to_string(h_) + " pixels is above the limit";
        return false;
    }
    return true;
}

bool NetpbmReader::feed(std::span<const uint8_t> bytes) {
    if (!error_.empty()) return false;
    while (!bytes.empty()) {
        if (need_ == 0) {
            header_.push_back(char(bytes[0]));
            bytes = bytes.subspan(1);
            if (header_.size() > 256) {
                error_ = "frame header too long";
                return false;
            }
            if (header_done(header_)) {
                if (!parse_header()) return false;
                header_.clear();
                need_ = size_t(w_) * size_t(h_) * size_t(channels_);
                pixels_.resize(need_);
                filled_ = 0;
            }
            continue;
        }
        const size_t take = std::min(need_ - filled_, bytes.size());
        std::memcpy(pixels_.data() + filled_, bytes.data(), take);
        filled_ += take;
        bytes = bytes.subspan(take);
        if (filled_ == need_) {
            need_ = 0;
            ++frames_;
            if (auto r = sink_(w_, h_, channels_, std::span<const uint8_t>(pixels_.data(), pixels_.size())); !r) {
                error_ = r.error().message;
                return false;
            }
        }
    }
    return true;
}

}  // namespace fp4::media::detail
