// program_tests.cpp - child processes and temporary files (server/media/program.h). This program is its own child: started
// with "--child <what>" it does what is asked and ends (run_child). Linux has more cases, with /bin/sh as the child.
#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#include <shellapi.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "sdk/sys/linux.h"
#endif

#include <algorithm>
#include <atomic>
#include <filesystem>

#include "server/media/ffmpeg.h"
#include "server/media/program.h"
#include "tests/media/media_tests.h"
#include "tests/media/support.h"
#ifdef _WIN32
#include "server/media/wide_windows.h"
#endif

namespace nibbler::media::test {

namespace {

struct Ran {
    Result<ProgramResult> result;
    std::string out;     // the first 64 MB of the standard output
    size_t bytes = 0;    // all of it
    double ms = 0;
    bool ok() const { return result.has_value(); }
};

// Stops the program once `stop_after` bytes of output have come.
Ran run(const std::string& exe, const std::vector<std::string>& args, uint32_t timeout_ms = 10'000, size_t stop_after = SIZE_MAX) {
    Ran ran;
    const double start = now_ms();
    ran.result = run_program(exe, args, [&](std::span<const uint8_t> c) {
        if (ran.out.size() < (size_t{64} << 20)) ran.out.append(reinterpret_cast<const char*>(c.data()), c.size());
        ran.bytes += c.size();
        return ran.bytes < stop_after;
    }, timeout_ms);
    ran.ms = now_ms() - start;
    return ran;
}

std::string own_path() {
#ifdef _WIN32
    wchar_t path[1024];
    return narrow({path, GetModuleFileNameW(nullptr, path, 1024)});
#else
    return sys::exe_path().string();
#endif
}

Ran child(std::vector<std::string> args, uint32_t timeout_ms = 10'000, size_t stop_after = SIZE_MAX) {
    static const std::string exe = own_path();
    args.insert(args.begin(), "--child");
    return run(exe, args, timeout_ms, stop_after);
}

#ifndef _WIN32
Ran sh(const std::string& script, uint32_t timeout_ms = 10'000, size_t stop_after = SIZE_MAX) {
    return run("/bin/sh", {"-c", script}, timeout_ms, stop_after);
}

// True once the process is gone or only waits for its parent to collect it; looks for up to two seconds, since a
// kill takes effect a moment after it is sent.
bool is_dead(long pid) {
    const std::string stat = "/proc/" + std::to_string(pid) + "/stat";
    for (int tries = 0; tries < 2000; ++tries) {
        const auto text = read_file(stat);
        if (text.empty()) return true;
        const std::string_view v(reinterpret_cast<const char*>(text.data()), text.size());
        const size_t paren = v.rfind(')');   // "<pid> (<name>) <state> ..."
        if (paren != std::string_view::npos && paren + 2 < v.size() && v[paren + 2] == 'Z') return true;
        usleep(1000);
    }
    return false;
}

size_t open_descriptors() {
    size_t n = 0;
    for ([[maybe_unused]] const auto& e : std::filesystem::directory_iterator("/proc/self/fd")) ++n;
    return n;
}

void linux_programs(std::string& what) {
    const size_t fds_before = open_descriptors();

    // arguments arrive as they are: no shell reads them, nothing to quote
    {
        const std::vector<std::string> args = {"a b",  "it's", "say \"hi\"", "back\\slash\\", "$HOME", "*",   "",
                                               "-n",   "a\tb", ";reboot",    "a\xc3\xa4\xe2\x82\xac",  "\xff\xfe"};
        std::vector<std::string> all = {"-c", "printf '%s\\n' \"$@\"", "sh"};
        all.insert(all.end(), args.begin(), args.end());
        std::string want;
        for (const auto& a : args) want += a + "\n";
        const Ran r = run("/bin/sh", all);
        expect(r.ok() && r.result->exit_code == 0 && r.out == want, "12 awkward arguments arrive unchanged");
    }
    // exit code, standard input, standard error
    {
        Ran r = sh("exit 7");
        expect(r.ok() && r.result->exit_code == 7 && !r.result->timed_out && !r.result->stopped, "exit code 7");
        r = sh("cat; echo end");
        expect(r.ok() && r.out == "end\n" && r.ms < 5000, "standard input is empty (/dev/null)");
        r = sh("echo one >&2; echo two; echo three >&2; exit 3");
        expect(r.ok() && r.out == "two\n" && r.result->errors == "one\nthree\n" && r.result->exit_code == 3,
               "standard error kept apart from standard output");
        r = sh("kill -SEGV $$");
        expect(r.ok() && r.result->exit_code == 128 + SIGSEGV, "a program that dies of a signal: 128 + its number (%d)",
               r.ok() ? r.result->exit_code : -1);
    }
    // both pipes at once: 3 MB of errors before the first byte of output (reading one pipe after the other would
    // wait for ever), then 50 MB of output
    {
        Ran r = sh("head -c 3000000 /dev/zero >&2; head -c 50000000 /dev/zero; echo last >&2");
        expect(r.ok() && r.out.size() == 50000000 && r.out.find_first_not_of('\0') == std::string::npos,
               "50 MB of output complete (%zu bytes)", r.out.size());
        expect(r.ok() && r.result->errors.size() <= 16384 && r.result->errors.ends_with("last\n"),
               "3 MB of errors: the last few KB kept (%zu bytes)", r.ok() ? r.result->errors.size() : size_t{0});
    }
    // the time limit: a silent program, and one that never stops writing
    size_t endless_mb = 0;
    {
        Ran r = sh("exec sleep 30", 300);
        expect(r.ok() && r.result->timed_out && !r.result->stopped && r.result->exit_code == 1 && r.ms >= 300 &&
                   r.ms < 1500,
               "a sleeping program is ended at the limit of 300 ms (%.0f ms)", r.ms);
        r = sh("exec yes", 300);
        expect(r.ok() && r.result->timed_out && r.ms >= 300 && r.ms < 1500 && r.bytes > 1000,
               "a program that writes without end is ended at the limit too (%.0f ms, %zu MB read)", r.ms,
               r.bytes >> 20);
        endless_mb = r.bytes >> 20;
        r = sh("exec yes", 10000, 1 << 20);
        expect(r.ok() && r.result->stopped && !r.result->timed_out && r.result->exit_code == 1 && r.ms < 1500,
               "the output callback stops the program (%.0f ms)", r.ms);
    }
    // what the program started goes with it
    {
        Ran r = sh("sleep 30 & echo $!; wait", 300);
        long pid = r.out.empty() ? 0 : std::atol(r.out.c_str());
        expect(r.ok() && r.result->timed_out && pid > 0 && is_dead(pid), "at the time limit the program's own child dies");
        r = sh("sleep 30 >/dev/null 2>&1 & echo $!");
        pid = r.out.empty() ? 0 : std::atol(r.out.c_str());
        expect(r.ok() && r.result->exit_code == 0 && r.ms < 1500 && pid > 0 && is_dead(pid),
               "a child left behind by a program that ended is killed");
        r = sh("sleep 30 & echo $!");   // the sleeper holds both pipes open
        pid = r.out.empty() ? 0 : std::atol(r.out.c_str());
        expect(r.ok() && r.result->exit_code == 0 && r.ms < 1500 && pid > 0 && is_dead(pid),
               "a child left behind holding the pipes does not keep us waiting (%.0f ms)", r.ms);
    }
    // exactly three descriptors reach the program, whatever this process has open as inheritable
    {
        const int leak = open("/dev/null", O_RDONLY);   // no O_CLOEXEC
        Ran r = sh("test -e /proc/$$/fd/" + std::to_string(leak) + " && echo open || echo closed");
        expect(r.ok() && r.out.starts_with("closed\n"), "a descriptor without O_CLOEXEC does not reach the program");
        close(leak);
    }
    // programs that cannot start
    {
        Ran r = run("/no/such/program", {});
        expect(!r.ok() && r.result.error().message == "program could not be started: No such file or directory",
               "a missing program: '%s'", r.ok() ? "" : r.result.error().message.c_str());
        r = run("/etc/hostname", {});
        expect(!r.ok() && r.result.error().message == "hostname could not be started: Permission denied",
               "a file that is no program: '%s'", r.ok() ? "" : r.result.error().message.c_str());
        r = run("/bin/sh", {"-c", "true", std::string(200000, 'x')});
        expect(!r.ok() && r.result.error().message == "the command line of 200016 characters is too long",
               "an argument the kernel refuses: '%s'", r.ok() ? "" : r.result.error().message.c_str());
    }
    // the program dies with the process that started it, even when that one is killed
    {
        int to_test[2];
        bool ok = pipe2(to_test, O_CLOEXEC) == 0;
        const pid_t server = ok ? fork() : -1;
        if (server == 0) {   // stands in for the server
            (void)run_program("/bin/sh", {"-c", "echo $$; exec sleep 30"},
                              [&](std::span<const uint8_t> c) { return write(to_test[1], c.data(), c.size()) > 0; }, 60000);
            _exit(0);
        }
        char text[32] = {};
        pollfd wait{to_test[0], POLLIN, 0};
        ok = server > 0 && poll(&wait, 1, 5000) == 1 && read(to_test[0], text, sizeof text - 1) > 0;
        const long sleeper = std::atol(text);
        if (server > 0) {
            kill(server, SIGKILL);
            waitpid(server, nullptr, 0);
        }
        expect(ok && sleeper > 0 && is_dead(sleeper), "the program dies when the process that started it is killed");
        if (to_test[0] >= 0) close(to_test[0]);
        if (to_test[1] >= 0) close(to_test[1]);
    }
    // eight threads start programs at the same time
    {
        std::atomic<int> good{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t)
            threads.emplace_back([&good, t] {
                for (int k = 0; k < 25; ++k) {
                    const std::string word = std::to_string(t * 100 + k);
                    const Ran r = run("/bin/echo", {word});
                    good += r.ok() && r.result->exit_code == 0 && r.out == word + "\n";
                }
            });
        for (std::thread& t : threads) t.join();
        expect(good == 200, "200 programs from 8 threads at once (%d good)", good.load());
    }
    // what starting a program costs
    std::vector<double> ms;
    for (int i = 0; i < 100; ++i) ms.push_back(run("/bin/true", {}).ms);
    std::sort(ms.begin(), ms.end());
    // nothing left behind: no child to collect, no descriptor more than at the start
    errno = 0;
    expect(waitpid(-1, nullptr, WNOHANG) == -1 && errno == ECHILD, "no child process left to collect");
    const size_t fds_after = open_descriptors();
    expect(fds_after == fds_before, "no descriptor left open (%zu before, %zu after)", fds_before, fds_after);
    char line[240];
    std::snprintf(line, sizeof line, "; Linux: both pipes, %zu MB from an endless writer in 300 ms, the program's children, death of the parent, "
                  "8 threads; /bin/true in %.2f ms", endless_mb, ms[ms.size() / 2]);
    what += line;
}
#endif

}  // namespace

int run_child(int argc, char** argv) {
    std::vector<std::string> args(argv + 2, argv + argc);
#ifdef _WIN32
    int n = 0;   // argv is in the machine's own code page
    wchar_t** wide = CommandLineToArgvW(GetCommandLineW(), &n);
    args.clear();
    for (int i = 2; i < n; ++i) args.push_back(narrow(wide[i]));
#endif
    const std::string what = args.empty() ? "" : args[0];
    if (what == "args") {
        for (size_t i = 1; i < args.size(); ++i) {
            std::fwrite(args[i].data(), 1, args[i].size(), stdout);
            std::fputc('\0', stdout);
        }
        return 7;
    }
    if (what == "input") {   // how many bytes the standard input has
        int n_read = 0;
        while (std::getchar() != EOF) ++n_read;
        std::printf("%d", n_read);
        return 0;
    }
    if (what == "sleep") {
        sleep_ms(30'000);
        return 0;
    }
    const std::string block(1 << 16, 'x');
    if (what == "both") {   // 3 MB of errors before the first byte of output
        for (int i = 0; i < 48; ++i) std::fwrite(block.data(), 1, block.size(), stderr);
        std::fputs("last words", stderr);
        for (int i = 0; i < 160; ++i) std::fwrite(block.data(), 1, block.size(), stdout);
        return 3;
    }
    if (what == "endless") {
        while (std::fwrite(block.data(), 1, block.size(), stdout) == block.size()) {
        }
    }
    return 1;
}

void test_programs() {
    Section s{"programs", "arguments, exit codes, both pipes, time limit, stop, temporary files"};
    const std::vector<std::string> args = {"a b",    "it's", "say \"hi\"", "back\\slash\\", "two \\\\ \\\"q\\\\", "$HOME %PATH%", "*",
                                           "",       "-n",   "a\tb",       ";reboot & dir",   "a\xC3\xA4\xE2\x82\xAC\xF0\x9F\x98\x80",
                                           "select='eq(n\\,3)+between(n\\,5\\,9)'"};
    std::vector<std::string> asked = {"args"};
    asked.insert(asked.end(), args.begin(), args.end());
    std::string want;
    for (const std::string& a : args) want += a + '\0';
    Ran r = child(asked);
    expect(r.ok() && r.result->exit_code == 7 && !r.result->timed_out && !r.result->stopped && r.out == want,
           "%zu awkward arguments arrive unchanged, exit code 7: %s", args.size(), r.ok() ? r.out.c_str() : r.result.error().message.c_str());
    r = child({"input"});
    expect(r.ok() && r.out == "0", "the standard input is empty");
    r = child({"both"});
    expect(r.ok() && r.result->exit_code == 3 && r.out.size() == size_t{160} << 16 && r.result->errors.size() <= 16384 &&
               r.result->errors.ends_with("last words"),
           "10 MB of output after 3 MB of errors, of which the last few KB are kept (%zu, %zu)", r.out.size(),
           r.ok() ? r.result->errors.size() : size_t{0});
    r = child({"sleep"}, 500);
    expect(r.ok() && r.result->timed_out && !r.result->stopped && r.ms >= 490 && r.ms < 3000, "a silent program ends at the limit of 500 ms (%.0f)",
           r.ms);
    r = child({"endless"}, 500);
    expect(r.ok() && r.result->timed_out && r.bytes > 1000 && r.ms >= 490 && r.ms < 3000, "an endless writer ends at the limit too (%.0f ms)", r.ms);
    r = child({"endless"}, 10'000, 1 << 20);
    expect(r.ok() && r.result->stopped && !r.result->timed_out && r.ms < 3000, "the sink stops the program (%.0f ms)", r.ms);
    r = run(temp_folder() + "/no-such-program", {});
    expect(!r.ok() && r.result.error().message.starts_with("no-such-program could not be started: ") && r.result.error().fault == Fault::broken,
           "a missing program: %s", r.ok() ? "started" : r.result.error().message.c_str());
    expect(find_program("no-such-program").empty(), "a program that is not on PATH");
    std::string path;
    {
        TempFile f;
        const std::vector<uint8_t> bytes = {1, 2, 3, 0, 255};
        expect(f.write(bytes).has_value() && read_file(f.path()) == bytes && files_in_temp() == 1, "a temporary file has its bytes");
        path = f.path();
#ifndef _WIN32
        struct stat st {};
        expect(stat(path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600, "only this user can read it");
#endif
    }
    expect(!std::filesystem::exists(path), "the temporary file goes with its object");

    // what a program said, without what differs from run to run
    expect(because("", "/tmp/x") == "" && because("one\ntwo\r\n", "/tmp/x") == ": two", "the last line of the errors");
    expect(because("[in#0 @ 0000021F5A3C0040] Error opening input: Bad data\nfile:/tmp/x: Bad data\n", "/tmp/x") == ": Bad data" &&
               because("[mov @ 0x7f @ 00ABcd] in /tmp/x: no", "/tmp/x") == ": [mov @ 0x7f] in the file: no" &&
               because("Error opening file:/tmp/x", "/tmp/x") == ": Error opening the file",
           "without the file's name and addresses: %s", because("[mov @ 0x7f @ 00ABcd] in /tmp/x: no", "/tmp/x").c_str());
#ifndef _WIN32
    linux_programs(s.what);
#endif
}

}  // namespace nibbler::media::test
