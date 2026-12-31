// program_linux.cpp - child processes and temporary files on Linux (program.h). The arguments go to the child as an argv
// array. One poll() loop reads both pipes and holds the time limit. The child sits in a process group of its own, which
// is killed when the limit passes or the caller stops it; when the server dies, the kernel kills the child.
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <memory>
#include <system_error>

#include "sdk/sys/linux.h"
#include "server/media/program.h"

extern char** environ;

namespace nibbler::media {

namespace {

struct Fd {
    int fd = -1;
    Fd() = default;
    explicit Fd(int v) : fd(v) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { reset(); }
    void reset() {
        if (fd >= 0) close(fd);
        fd = -1;
    }
};

std::string os_error(int code) { return std::generic_category().message(code); }

// What the child needs between its birth and execve(), all of it made before the child exists.
struct Launch {
    const char* exe = nullptr;
    char* const* argv = nullptr;
    int fds[3] = {-1, -1, -1};          // become standard input, output and error
    pid_t server = 0;
    const sigset_t* signal_mask = nullptr;
    int error = 0;                      // errno of the step that failed; read by the parent (shared memory)
};

// Runs in the child, which shares the server's memory until execve() (CLONE_VM): only system calls here, no
// allocation, nothing that takes a lock, and it never returns into the server's code.
int launch_child(void* arg) {
    Launch& l = *static_cast<Launch*>(arg);
    // The server's signal handlers must not run in here; the new program starts with every signal at its default.
    struct sigaction standard {};
    standard.sa_handler = SIG_DFL;
    for (int sig = 1; sig < NSIG; ++sig) sigaction(sig, &standard, nullptr);   // refused for KILL and STOP: fine
    bool ok = setpgid(0, 0) == 0;   // a group of its own: what it starts can be killed with it
    // The kernel kills the child when the server (the thread that started it) dies, however it dies. If the server
    // died before this call, nobody would be told: look once.
    ok = ok && prctl(PR_SET_PDEATHSIG, SIGKILL) == 0;
    if (ok && getppid() != l.server) _exit(127);
    for (int k = 0; ok && k < 3; ++k)   // out of the way of the numbers 0..2 that are written next
        if (l.fds[k] < 3) ok = (l.fds[k] = fcntl(l.fds[k], F_DUPFD, 3)) >= 0;
    for (int k = 0; ok && k < 3; ++k) ok = dup2(l.fds[k], k) == k;
    if (ok) {
        // Exactly these three go to the new program, whatever else the server has open without O_CLOEXEC. A
        // kernel before 5.9 has no close_range(); then O_CLOEXEC on our own descriptors is all there is.
        close_range(3, ~0u, 0);
        sigprocmask(SIG_SETMASK, l.signal_mask, nullptr);
        execve(l.exe, l.argv, environ);
    }
    l.error = errno;
    _exit(127);
}

uint64_t ms_to_ns(uint64_t ms) { return ms * 1'000'000ull; }

// The file's name alone, for errors: they may reach a client, and the folders are not its business.
std::string file_name(const std::string& path) { return path.substr(path.find_last_of("/") + 1); }

}  // namespace

std::string find_program(std::string_view name) {
    const char* env = std::getenv("PATH");
    if (!env) return {};
    const std::string_view path = env;
    for (size_t pos = 0; pos <= path.size();) {
        size_t end = path.find(':', pos);
        if (end == std::string_view::npos) end = path.size();
        std::string full(path.substr(pos, end - pos));
        pos = end + 1;
        if (full.empty()) continue;   // the current folder to a shell, not here
        if (full.back() != '/') full += '/';
        full += name;
        struct stat st;
        if (stat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode) && access(full.c_str(), X_OK) == 0) return full;
    }
    return {};
}

Result<ProgramResult> run_program(const std::string& exe, const std::vector<std::string>& args, const OutputSink& output,
                                  uint32_t timeout_ms) {
    std::vector<char*> argv;   // execve() takes them as char*, and changes nothing
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char*>(exe.c_str()));
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);

    // O_CLOEXEC on everything: another thread may start a program at the same moment and must not hand it these.
    int out_pipe[2], err_pipe[2];
    if (pipe2(out_pipe, O_CLOEXEC) != 0) return fail(Fault::broken, "pipe: {}", os_error(errno));
    Fd out_read(out_pipe[0]), out_write(out_pipe[1]);
    if (pipe2(err_pipe, O_CLOEXEC) != 0) return fail(Fault::broken, "pipe: {}", os_error(errno));
    Fd err_read(err_pipe[0]), err_write(err_pipe[1]);
    // 1 MiB instead of 64 KiB: a 1920x1080 frame is 6 MB, and the writer sleeps each time the pipe
    // is full. Refused above /proc/sys/fs/pipe-max-size (1 MiB unless changed); then the pipe stays as it is.
    fcntl(out_read.fd, F_SETPIPE_SZ, 1 << 20);
    Fd nul(open("/dev/null", O_RDONLY | O_CLOEXEC));
    if (nul.fd < 0) return fail(Fault::broken, "opening /dev/null: {}", os_error(errno));

    // The child is made the way posix_spawn() makes one: it borrows the server's memory until execve() and this
    // thread sleeps meanwhile (CLONE_VM | CLONE_VFORK), so starting ffmpeg costs the same whether the server holds
    // 1 GB or 100 (fork() would copy the page tables). posix_spawn() itself cannot ask the kernel to kill the child
    // when the server dies; that is the one reason this is not a call to it.
    const size_t stack_bytes = 64 << 10;
    const auto stack = std::make_unique_for_overwrite<char[]>(stack_bytes);
    Launch launch;
    launch.exe = exe.c_str();
    launch.argv = argv.data();
    launch.fds[0] = nul.fd;
    launch.fds[1] = out_write.fd;
    launch.fds[2] = err_write.fd;
    launch.server = getpid();
    // No signal handler of the server may run in the child while the two share memory: all signals wait.
    sigset_t all, before;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &before);
    launch.signal_mask = &before;
    int pidfd_raw = -1;
    const pid_t pid = clone(launch_child, stack.get() + stack_bytes, CLONE_VM | CLONE_VFORK | CLONE_PIDFD | SIGCHLD,
                            &launch, &pidfd_raw);
    const int clone_error = errno;
    pthread_sigmask(SIG_SETMASK, &before, nullptr);
    out_write.reset();   // the child holds its own copies; EOF comes when it exits
    err_write.reset();
    nul.reset();
    if (pid < 0) return fail(Fault::broken, "{} could not be started: {}", file_name(exe), os_error(clone_error));
    Fd pidfd(pidfd_raw);   // readable once the child has ended
    if (launch.error != 0) {
        siginfo_t gone{};
        while (waitid(P_PIDFD, static_cast<id_t>(pidfd.fd), &gone, WEXITED) != 0 && errno == EINTR) {
        }
        if (launch.error == E2BIG) {
            size_t chars = exe.size();
            for (const auto& a : args) chars += 1 + a.size();
            return fail(Fault::broken, "the command line of {} characters is too long", chars);
        }
        return fail(Fault::broken, "{} could not be started: {}", file_name(exe), os_error(launch.error));
    }

    // One loop for both pipes, the end of the child and the time limit. Killing means the child and its whole group, at
    // once (SIGKILL).
    ProgramResult result;
    const bool limited = timeout_ms != UINT32_MAX;   // as INFINITE on Windows
    const uint64_t deadline = sys::monotonic_ns() + ms_to_ns(timeout_ms);
    bool killed = false, exited = false;
    const auto end_child = [&] {
        if (killed) return;
        killed = true;
        kill(pid, SIGKILL);    // not reaped yet, so the number is still its own
        kill(-pid, SIGKILL);
    };
    std::vector<uint8_t> buf(size_t{1} << 20);
    while (!exited || out_read.fd >= 0 || err_read.fd >= 0) {
        int wait_ms = -1;
        if (exited) {
            wait_ms = 0;   // what the child wrote is in the pipes already: take it, wait for nobody else
        } else if (limited && !killed) {
            const uint64_t now = sys::monotonic_ns();
            if (now >= deadline) {   // looked at on every turn: a child that writes without end must not escape it
                result.timed_out = true;
                end_child();
            } else {
                wait_ms = static_cast<int>(std::min<uint64_t>((deadline - now + 999'999) / 1'000'000, INT_MAX));
            }
        }
        pollfd fds[3] = {{out_read.fd, POLLIN, 0}, {err_read.fd, POLLIN, 0}, {exited ? -1 : pidfd.fd, POLLIN, 0}};
        const int ready = poll(fds, 3, wait_ms);
        if (ready < 0) {
            if (errno == EINTR) continue;
            end_child();
            break;
        }
        if (ready == 0) {
            if (exited) break;   // the pipes are empty and still open: something the child started holds them
            continue;            // the time limit: the next turn sees it
        }
        if (fds[0].revents) {
            const ssize_t n = read(out_read.fd, buf.data(), buf.size());
            if (n > 0) {
                if (!result.stopped && !output(std::span<const uint8_t>(buf.data(), static_cast<size_t>(n)))) {
                    result.stopped = true;
                    end_child();
                }
            } else if (n == 0 || errno != EINTR) {
                out_read.reset();
            }
        }
        if (fds[1].revents) {
            char text[4096];
            const ssize_t n = read(err_read.fd, text, sizeof text);
            if (n > 0) {
                result.errors.append(text, static_cast<size_t>(n));
                if (result.errors.size() > 16384) result.errors.erase(0, result.errors.size() - 8192);
            } else if (n == 0 || errno != EINTR) {
                err_read.reset();
            }
        }
        if (fds[2].revents) exited = true;
    }
    // Whatever the child left behind in its group goes too. The child is still a zombie here, so its number cannot have
    // gone to an unrelated group.
    kill(-pid, SIGKILL);
    siginfo_t status{};
    int waited;
    while ((waited = waitid(P_PIDFD, static_cast<id_t>(pidfd.fd), &status, WEXITED)) != 0 && errno == EINTR) {
    }
    if (waited == 0) {
        // Ended by us: 1, the code TerminateProcess() gives it on Windows. By another signal: 128 + its number.
        if (status.si_code == CLD_EXITED) result.exit_code = status.si_status;
        else result.exit_code = killed ? 1 : 128 + status.si_status;
    }
    return result;
}

TempFile::~TempFile() {
    if (!path_.empty()) unlink(path_.c_str());
}

Result<> TempFile::write(std::span<const uint8_t> bytes) {
    const char* dir = std::getenv("TMPDIR");
    std::string name = dir && *dir ? dir : "/tmp";
    if (name.back() != '/') name += '/';
    name += "nbmXXXXXX";
    Fd f(mkostemp(name.data(), O_CLOEXEC));   // mode 0600: /tmp is shared, the picture is the user's
    if (f.fd < 0) return fail(Fault::broken, "a temporary file could not be created: {}", os_error(errno));
    path_ = name;   // it exists, still empty: from here on the destructor deletes it
    for (size_t done = 0; done < bytes.size();) {
        const ssize_t wrote = ::write(f.fd, bytes.data() + done, bytes.size() - done);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0)
            return fail(Fault::broken, "a temporary file could not be written: {}", os_error(wrote < 0 ? errno : EIO));
        done += static_cast<size_t>(wrote);
    }
    return {};
}

}  // namespace nibbler::media
