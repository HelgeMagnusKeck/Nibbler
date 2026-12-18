// reader.cpp - the completion-port read queue.
#include "src/load/reader.h"

#ifdef _WIN32
#include <windows.h>

namespace fp4::load {

struct ReadQueue::Request {
    OVERLAPPED ov{};   // first member: the completion packet's OVERLAPPED* is the Request*
    uint32_t tag = 0;
    bool busy = false;
};

Result<std::unique_ptr<ReadQueue>> ReadQueue::open(std::span<const std::filesystem::path> files, uint32_t max_requests) {
    std::unique_ptr<ReadQueue> q(new ReadQueue());
    q->port_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
    if (!q->port_) return fail("CreateIoCompletionPort failed ({})", GetLastError());
    for (size_t i = 0; i < files.size(); ++i) {
        HANDLE h = CreateFileW(files[i].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) return fail("cannot open {} unbuffered ({})", files[i].string(), GetLastError());
        q->handles_.push_back(h);
        if (!CreateIoCompletionPort(h, q->port_, i, 0))
            return fail("cannot attach {} to the completion port ({})", files[i].string(), GetLastError());
    }
    q->max_requests_ = max_requests;
    q->requests_ = std::make_unique<Request[]>(max_requests);
    for (uint32_t i = 0; i < max_requests; ++i) q->requests_[i].tag = i;
    return q;
}

ReadQueue::~ReadQueue() {
    for (void* h : handles_) CancelIoEx(h, nullptr);
    // Every request still in flight posts a packet (completed or cancelled); its OVERLAPPED must live until then.
    while (in_flight_ > 0) {
        DWORD bytes = 0;
        ULONG_PTR key = 0;
        OVERLAPPED* ov = nullptr;
        if (!GetQueuedCompletionStatus(port_, &bytes, &key, &ov, 5000) && !ov) break;
        --in_flight_;
    }
    for (void* h : handles_) CloseHandle(h);
    if (port_) CloseHandle(port_);
}

Result<void> ReadQueue::submit(uint32_t file, uint64_t offset, uint32_t bytes, void* buffer, uint32_t tag) {
    if (tag >= max_requests_ || requests_[tag].busy) return fail("read tag {} is not free", tag);
    if ((offset | bytes | reinterpret_cast<uintptr_t>(buffer)) & 4095)
        return fail("unbuffered read not aligned to 4096 (offset {}, {} bytes)", offset, bytes);
    Request& r = requests_[tag];
    r.ov = OVERLAPPED{};
    r.ov.Offset = static_cast<DWORD>(offset);
    r.ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    if (!ReadFile(handles_[file], buffer, bytes, nullptr, &r.ov)) {
        const DWORD e = GetLastError();
        // A read that starts at or past the end of the file fails at once; nothing is queued.
        if (e != ERROR_IO_PENDING) return fail("ReadFile at {} failed ({})", offset, e);
    }
    r.busy = true;
    ++in_flight_;
    return {};
}

Result<size_t> ReadQueue::wait(std::span<Done> out) {
    OVERLAPPED_ENTRY entries[64];
    const ULONG want = static_cast<ULONG>(out.size() < 64 ? out.size() : 64);
    ULONG got = 0;
    if (!GetQueuedCompletionStatusEx(port_, entries, want, &got, INFINITE, FALSE))
        return fail("GetQueuedCompletionStatusEx failed ({})", GetLastError());
    for (ULONG i = 0; i < got; ++i) {
        auto* r = reinterpret_cast<Request*>(entries[i].lpOverlapped);
        DWORD bytes = 0;
        uint32_t error = 0;
        if (!GetOverlappedResult(handles_[entries[i].lpCompletionKey], &r->ov, &bytes, FALSE)) {
            error = GetLastError();
            if (error == ERROR_HANDLE_EOF) error = 0;
        }
        r->busy = false;
        --in_flight_;
        out[i] = Done{r->tag, static_cast<uint32_t>(bytes), error};
    }
    return static_cast<size_t>(got);
}

}  // namespace fp4::load
#else   // Linux: O_DIRECT (the page cache bypassed, as FILE_FLAG_NO_BUFFERING) + pread on a pool of reader threads;
        // their completions go through one queue, as the completion port's packets do.
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace fp4::load {

struct ReadQueue::Request {
    uint32_t tag = 0;
    bool busy = false;
};

namespace {
struct Job {
    int fd = -1;
    uint64_t offset = 0;
    uint32_t bytes = 0;
    void* buffer = nullptr;
    uint32_t tag = 0;
};

struct Pool {
    std::mutex m;
    std::condition_variable work_cv, done_cv;
    std::deque<Job> work;
    std::deque<ReadQueue::Done> done;
    std::vector<std::thread> threads;
    bool stop = false;

    void run() {
        for (;;) {
            Job job;
            const Job* r = &job;
            {
                std::unique_lock lock(m);
                work_cv.wait(lock, [&] { return stop || !work.empty(); });
                if (work.empty()) return;   // stop, nothing left
                job = work.front();
                work.pop_front();
            }
            uint64_t got = 0;
            uint32_t error = 0;
            while (got < r->bytes) {
                const ssize_t n = pread(r->fd, static_cast<char*>(r->buffer) + got, r->bytes - got,
                                        static_cast<off_t>(r->offset + got));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    error = static_cast<uint32_t>(errno);
                    break;
                }
                if (n == 0) break;   // end of the file: fewer bytes, as a Windows read past the end
                got += static_cast<uint64_t>(n);
                if ((got & 4095) != 0) break;   // a short O_DIRECT read only happens at the end of the file
            }
            {
                std::lock_guard lock(m);
                done.push_back(ReadQueue::Done{r->tag, static_cast<uint32_t>(got), error});
            }
            done_cv.notify_one();
        }
    }
};
}  // namespace

Result<std::unique_ptr<ReadQueue>> ReadQueue::open(std::span<const std::filesystem::path> files, uint32_t max_requests) {
    std::unique_ptr<ReadQueue> q(new ReadQueue());
    for (size_t i = 0; i < files.size(); ++i) {
        const int fd = ::open(files[i].c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) return fail("cannot open {} unbuffered (errno {})", files[i].string(), errno);
        posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        q->handles_.push_back(reinterpret_cast<void*>(static_cast<intptr_t>(fd)));
    }
    q->max_requests_ = max_requests;
    q->requests_ = std::make_unique<Request[]>(max_requests);
    for (uint32_t i = 0; i < max_requests; ++i) q->requests_[i].tag = i;
    auto* pool = new Pool();
    q->port_ = pool;
    const uint32_t threads = max_requests < 8 ? (max_requests ? max_requests : 1) : 8;
    for (uint32_t i = 0; i < threads; ++i) pool->threads.emplace_back([pool] { pool->run(); });
    return q;
}

ReadQueue::~ReadQueue() {
    if (auto* pool = static_cast<Pool*>(port_)) {
        {
            std::lock_guard lock(pool->m);
            pool->work.clear();   // not started: cancelled
            pool->stop = true;
        }
        pool->work_cv.notify_all();
        for (std::thread& t : pool->threads) t.join();   // reads already running end first
        delete pool;
    }
    for (void* h : handles_) ::close(static_cast<int>(reinterpret_cast<intptr_t>(h)));
}

Result<void> ReadQueue::submit(uint32_t file, uint64_t offset, uint32_t bytes, void* buffer, uint32_t tag) {
    if (tag >= max_requests_ || requests_[tag].busy) return fail("read tag {} is not free", tag);
    if ((offset | bytes | reinterpret_cast<uintptr_t>(buffer)) & 4095)
        return fail("unbuffered read not aligned to 4096 (offset {}, {} bytes)", offset, bytes);
    Request& r = requests_[tag];
    const Job job{static_cast<int>(reinterpret_cast<intptr_t>(handles_[file])), offset, bytes, buffer, tag};
    r.busy = true;
    ++in_flight_;
    auto* pool = static_cast<Pool*>(port_);
    {
        std::lock_guard lock(pool->m);
        pool->work.push_back(job);
    }
    pool->work_cv.notify_one();
    return {};
}

Result<size_t> ReadQueue::wait(std::span<Done> out) {
    auto* pool = static_cast<Pool*>(port_);
    const size_t want = out.size() < 64 ? out.size() : 64;
    if (want == 0) return size_t{0};
    std::unique_lock lock(pool->m);
    pool->done_cv.wait(lock, [&] { return !pool->done.empty(); });
    size_t got = 0;
    while (got < want && !pool->done.empty()) {
        const Done d = pool->done.front();
        pool->done.pop_front();
        requests_[d.tag].busy = false;
        --in_flight_;
        out[got++] = d;
    }
    return got;
}

}  // namespace fp4::load
#endif
