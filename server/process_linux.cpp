// process_linux.cpp - process.h on Linux.
#include <sys/eventfd.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdlib>

#include "sdk/sys/linux.h"
#include "server/process.h"

namespace nibbler {

namespace {

// The way from the signal handler to wait(): write() is one of the calls a handler may make, and the counter keeps a
// signal that comes before the read.
int g_asked = -1;

void on_signal(int) {
    const int saved = errno;   // the interrupted code may be between a call and its look at errno
    const uint64_t one = 1;
    (void)!write(g_asked, &one, sizeof one);
    errno = saved;
}

constexpr int kSignals[] = {SIGINT, SIGTERM, SIGHUP};

}  // namespace

std::vector<std::string> arguments(int argc, char** argv) { return {argv + (argc > 0), argv + argc}; }

std::filesystem::path program_folder() { return sys::exe_path().parent_path(); }

std::filesystem::path data_folder() {
    if (const char* data = std::getenv("XDG_DATA_HOME"); data && data[0] == '/') return std::filesystem::path(data) / "nibbler";
    const char* home = std::getenv("HOME");
    return std::filesystem::path(home ? home : "/tmp") / ".local/share/nibbler";
}

std::vector<std::string> computer_names() {
    // What the kernel knows; asking a name server could take long.
    char name[256] = {};
    if (gethostname(name, sizeof name - 1) != 0 || name[0] == '\0') return {};
    const std::string full = name, first = full.substr(0, full.find('.'));
    return {full, first, first + ".local"};
}

struct StopRequest::Impl {
    bool set[3] = {};
    void defaults() {
        for (int i = 0; i < 3; ++i)
            if (set[i]) std::signal(kSignals[i], SIG_DFL);
    }
};

StopRequest::StopRequest() : impl_(std::make_unique<Impl>()) {
    g_asked = eventfd(0, EFD_CLOEXEC);
    struct sigaction action {};
    action.sa_handler = on_signal;
    sigemptyset(&action.sa_mask);
    // A thread the signal lands on goes on with the call it was in. The same signal again ends the process: whatever
    // hangs, a load or the stop, can be ended by hand.
    action.sa_flags = SA_RESTART | SA_RESETHAND;
    for (int i = 0; i < 3; ++i) {
        struct sigaction before {};
        // nohup starts a program with SIGHUP ignored, and it stays so.
        if (sigaction(kSignals[i], nullptr, &before) == 0 && before.sa_handler == SIG_IGN && kSignals[i] == SIGHUP) continue;
        impl_->set[i] = sigaction(kSignals[i], &action, nullptr) == 0;
    }
}

StopRequest::~StopRequest() {
    impl_->defaults();
    close(g_asked);
    g_asked = -1;
}

void StopRequest::wait() {
    uint64_t n = 0;
    while (read(g_asked, &n, sizeof n) < 0 && errno == EINTR) {
    }
    impl_->defaults();
}

}  // namespace nibbler
