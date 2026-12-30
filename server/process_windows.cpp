// process_windows.cpp - process.h on Windows.
#include <windows.h>
#include <shellapi.h>
#include <shlobj_core.h>

#include <atomic>

#include "server/process.h"

namespace nibbler {

namespace {

HANDLE g_asked = nullptr;
std::atomic<bool> g_stopping{false};

BOOL WINAPI on_control(DWORD event) {
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT) {
        if (g_stopping.exchange(true)) return FALSE;   // the default action: the process ends now
        SetEvent(g_asked);
        return TRUE;
    }
    // The console closes or the user logs off: Windows ends the process when this returns, or after some seconds.
    SetEvent(g_asked);
    Sleep(INFINITE);
    return TRUE;
}

std::string utf8(const wchar_t* s) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, s, -1, nullptr, 0, nullptr, nullptr);
    std::string out(n > 0 ? static_cast<size_t>(n) : 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, s, -1, out.data(), n, nullptr, nullptr);
    out.pop_back();
    return out;
}

}  // namespace

std::vector<std::string> arguments(int, char**) {
    // argv has the console's code page, which cannot hold every folder's name.
    std::vector<std::string> out;
    int n = 0;
    wchar_t** wide = CommandLineToArgvW(GetCommandLineW(), &n);
    for (int i = 1; i < n; ++i) out.push_back(utf8(wide[i]));
    LocalFree(wide);
    return out;
}

std::filesystem::path program_folder() {
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (n == 0 || n >= path.size()) return {};
    path.resize(n);
    return std::filesystem::path(path).parent_path();
}

std::filesystem::path data_folder() {
    wchar_t* path = nullptr;
    std::filesystem::path folder;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &path))) folder = path;
    CoTaskMemFree(path);
    return folder / "Nibbler";
}

std::vector<std::string> computer_names() {
    std::vector<std::string> names;
    for (const COMPUTER_NAME_FORMAT format : {ComputerNameDnsHostname, ComputerNameDnsFullyQualified}) {
        wchar_t name[256];
        DWORD size = 256;
        if (GetComputerNameExW(format, name, &size) && size > 0) names.push_back(utf8(name));
    }
    if (!names.empty()) names.push_back(names.front() + ".local");
    return names;
}

struct StopRequest::Impl {
    HANDLE asked[2] = {};
};

StopRequest::StopRequest() : impl_(std::make_unique<Impl>()) {
    impl_->asked[0] = g_asked = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    // "Local": only programs of the same logon session see it.
    const std::wstring name = L"Local\\nibbler-stop-" + std::to_wstring(GetCurrentProcessId());
    impl_->asked[1] = CreateEventW(nullptr, TRUE, FALSE, name.c_str());
    SetConsoleCtrlHandler(on_control, TRUE);
}

StopRequest::~StopRequest() {
    SetConsoleCtrlHandler(on_control, FALSE);
    for (HANDLE h : impl_->asked)
        if (h) CloseHandle(h);
}

void StopRequest::wait() {
    WaitForMultipleObjects(impl_->asked[1] ? 2 : 1, impl_->asked, FALSE, INFINITE);
    g_stopping = true;
}

}  // namespace nibbler
