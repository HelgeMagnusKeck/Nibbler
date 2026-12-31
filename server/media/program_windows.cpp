// program_windows.cpp - child processes and temporary files on Windows (program.h). The child runs in a job object that
// ends it when the server ends; one thread keeps its standard error, one watches the time.
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <thread>

#include "server/media/program.h"
#include "server/media/wide_windows.h"

namespace nibbler::media {

namespace {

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

// The file's name alone, for errors: they may reach a client, and the folders are not its business.
std::string file_name(const std::string& path) { return path.substr(path.find_last_of("/\\") + 1); }

}  // namespace

std::string find_program(std::string_view name) {
    const DWORD n = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    if (n == 0) return {};
    std::wstring path(n, L'\0');
    path.resize(GetEnvironmentVariableW(L"PATH", path.data(), n));
    const std::wstring file = widen(name) + L".exe";
    for (size_t pos = 0; pos <= path.size();) {   // not SearchPath, which also looks in the current folder
        size_t end = path.find(L';', pos);
        if (end == std::wstring::npos) end = path.size();
        std::wstring full = path.substr(pos, end - pos);
        pos = end + 1;
        if (full.size() >= 2 && full.front() == L'"' && full.back() == L'"') full = full.substr(1, full.size() - 2);
        if (full.empty()) continue;
        if (full.back() != L'\\' && full.back() != L'/') full += L'\\';
        full += file;
        const DWORD attributes = GetFileAttributesW(full.c_str());
        if (attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY)) return narrow(full);
    }
    return {};
}

Result<ProgramResult> run_program(const std::string& exe, const std::vector<std::string>& args, const OutputSink& output,
                                  uint32_t timeout_ms) {
    const std::wstring program = widen(exe);
    std::wstring cmd;
    append_quoted(cmd, program);
    for (const std::string& a : args) append_quoted(cmd, widen(a));
    if (cmd.size() >= 32000)   // CreateProcess takes 32,767
        return fail(Fault::broken, "the command line of {} characters is too long for Windows", cmd.size());

    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE out_r = nullptr, out_w = nullptr, err_r = nullptr, err_w = nullptr;
    if (!CreatePipe(&out_r, &out_w, &sa, 1 << 20)) return fail(Fault::broken, "CreatePipe: {}", win_error(GetLastError()));
    Handle out_read(out_r), out_write(out_w);
    if (!CreatePipe(&err_r, &err_w, &sa, 0)) return fail(Fault::broken, "CreatePipe: {}", win_error(GetLastError()));
    Handle err_read(err_r), err_write(err_w);
    SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0);
    Handle nul(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr));
    if (!nul.h) return fail(Fault::broken, "opening NUL: {}", win_error(GetLastError()));

    // Exactly these three handles go to the child, whatever else this process has open as inheritable.
    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    std::vector<uint8_t> attr_buf(attr_size);
    auto* attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
    if (!InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size))
        return fail(Fault::broken, "InitializeProcThreadAttributeList: {}", win_error(GetLastError()));
    HANDLE inherit[3] = {nul.h, out_w, err_w};
    if (!UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof inherit, nullptr,
                                   nullptr)) {
        DeleteProcThreadAttributeList(attrs);
        return fail(Fault::broken, "UpdateProcThreadAttribute: {}", win_error(GetLastError()));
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
        return fail(Fault::broken, "CreateJobObject: {}", win_error(GetLastError()));
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job.h, JobObjectExtendedLimitInformation, &limits, sizeof limits);

    PROCESS_INFORMATION pi{};
    const BOOL created = CreateProcessW(program.c_str(), cmd.data(), nullptr, nullptr, TRUE,
                                        CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                        nullptr, &si.StartupInfo, &pi);
    const DWORD create_error = GetLastError();
    DeleteProcThreadAttributeList(attrs);
    out_write.reset();   // the child holds its own copies; EOF comes when it exits
    err_write.reset();
    nul.reset();
    if (!created) return fail(Fault::broken, "{} could not be started: {}", file_name(exe), win_error(create_error));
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
        return fail(Fault::broken, "no thread could be started for {}", file_name(exe));
    }

    std::vector<uint8_t> buf(size_t{1} << 20);
    for (;;) {
        DWORD n = 0;
        if (!ReadFile(out_r, buf.data(), static_cast<DWORD>(buf.size()), &n, nullptr) || n == 0) break;
        if (!result.stopped && !output(std::span<const uint8_t>(buf.data(), n))) {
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
    result.exit_code = static_cast<int>(code);
    result.timed_out = timed_out;
    return result;
}

TempFile::~TempFile() {
    if (path_.empty()) return;
    // ffmpeg has ended by now, but a virus scanner may still read the file it has just seen written.
    const std::wstring path = widen(path_);
    for (int i = 0; i < 20 && !DeleteFileW(path.c_str()); ++i) {
        const DWORD error = GetLastError();
        if (error != ERROR_SHARING_VIOLATION && error != ERROR_ACCESS_DENIED) return;
        Sleep(10);
    }
}

Result<> TempFile::write(std::span<const uint8_t> bytes) {
    wchar_t dir[MAX_PATH + 1];
    const DWORD n = GetTempPathW(MAX_PATH + 1, dir);
    if (n == 0 || n > MAX_PATH) return fail(Fault::broken, "there is no folder for temporary files: {}", win_error(GetLastError()));
    wchar_t name[MAX_PATH + 1];
    if (!GetTempFileNameW(dir, L"nbm", 0, name))
        return fail(Fault::broken, "a temporary file could not be created: {}", win_error(GetLastError()));
    path_ = narrow(name);   // it exists, still empty: from here on the destructor deletes it
    Handle f(CreateFileW(name, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY, nullptr));
    if (!f.h) return fail(Fault::broken, "a temporary file could not be created: {}", win_error(GetLastError()));
    for (size_t done = 0; done < bytes.size();) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes.size() - done, size_t{1} << 30));
        DWORD wrote = 0;
        if (!WriteFile(f.h, bytes.data() + done, chunk, &wrote, nullptr) || wrote == 0)
            return fail(Fault::broken, "a temporary file could not be written: {}", win_error(GetLastError()));
        done += wrote;
    }
    return {};
}

}  // namespace nibbler::media
