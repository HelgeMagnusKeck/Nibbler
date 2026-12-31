// stream.h - host-side helpers for launching work: a stream, a graph captured once and launched many times, the word in
// pinned memory a waiting thread spins on, and a timer. kernels.cuh has the device side.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <utility>

#include "sdk/nvidia/arena.h"
#include "sdk/nvidia/device.h"

namespace nibbler::gpu {

// An owned non-blocking stream. priority: 0 = normal; DeviceInfo::priority_greatest = highest.
class Stream {
public:
    static Result<Stream> create(int priority = 0);
    Stream() = default;
    Stream(Stream&& o) noexcept : s_(std::exchange(o.s_, nullptr)) {}
    Stream& operator=(Stream&& o) noexcept {
        std::swap(s_, o.s_);
        return *this;
    }
    ~Stream();
    cudaStream_t get() const noexcept { return s_; }
    Result<> sync() const;

private:
    cudaStream_t s_ = nullptr;
};

// One executable graph, built once. A kernel launch costs 18 us, inside a graph 0.44 to 0.75. Its nodes' parameters are
// never updated: values that change per launch live in device or pinned memory.
class Graph {
public:
    // Captures everything `record()` enqueues on `stream` (kernels launched with launch_pdl get programmatic
    // edges), instantiates the graph and uploads it on `stream`. `record` returns Result<>.
    template <class F>
    static Result<Graph> capture(cudaStream_t stream, F&& record) {
        NIBBLER_TRY(begin(stream));
        Result<> r = record();
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(stream, &g);
        if (!r) {
            if (g) cudaGraphDestroy(g);
            return std::unexpected(r.error());
        }
        NIBBLER_TRY(check(e, "cudaStreamEndCapture"));
        return finish(g, stream);
    }
    Graph() = default;
    Graph(Graph&& o) noexcept : exec_(std::exchange(o.exec_, nullptr)), nodes_(o.nodes_) {}
    Graph& operator=(Graph&& o) noexcept {
        std::swap(exec_, o.exec_);
        nodes_ = o.nodes_;
        return *this;
    }
    ~Graph();

    Result<> launch(cudaStream_t stream) const { return check(cudaGraphLaunch(exec_, stream), "cudaGraphLaunch"); }
    size_t nodes() const noexcept { return nodes_; }

private:
    static Result<> begin(cudaStream_t stream);
    static Result<Graph> finish(cudaGraph_t graph, cudaStream_t stream);
    cudaGraphExec_t exec_ = nullptr;
    size_t nodes_ = 0;
};

// A 32-bit word in pinned memory that the last kernel of a round sets to the round's number (kernels.cuh, signal_done).
// The launch thread spins on it: it knows 0.1 us after the GPU wrote it. One cache line of its own.
class DoneWord {
public:
    static Result<DoneWord> create(Arena& arena);
    DoneWord() = default;

    uint32_t* device_ptr() const noexcept { return static_cast<uint32_t*>(span_.dev); }
    uint32_t load() const noexcept {
        return std::atomic_ref<uint32_t>(*static_cast<uint32_t*>(span_.host)).load(std::memory_order_acquire);
    }
    void reset(uint32_t value) noexcept {
        std::atomic_ref<uint32_t>(*static_cast<uint32_t*>(span_.host)).store(value, std::memory_order_release);
    }

    // Spins until the word equals `seq`. Every 2^16 spins it asks the stream for an error (a failed kernel never
    // writes the word); gives up after `timeout_ms`. After a time-out the GPU may still be working on the round: the
    // engine must not go on. `naps`: after the first 20 ms it sleeps, half a millisecond at a time. A core that spins
    // takes power the GPU could have where both share a limit.
    Result<> wait(uint32_t seq, cudaStream_t stream, double timeout_ms = 2000.0, bool naps = false) const;

private:
    HostSpan span_;
};

// Time between two points of a stream, from CUDA events.
class EventTimer {
public:
    static Result<EventTimer> create();
    EventTimer() = default;
    EventTimer(EventTimer&& o) noexcept : a_(std::exchange(o.a_, nullptr)), b_(std::exchange(o.b_, nullptr)) {}
    EventTimer& operator=(EventTimer&& o) noexcept {
        std::swap(a_, o.a_);
        std::swap(b_, o.b_);
        return *this;
    }
    ~EventTimer();
    Result<> start(cudaStream_t s) const { return check(cudaEventRecord(a_, s), "cudaEventRecord"); }
    Result<> stop(cudaStream_t s) const { return check(cudaEventRecord(b_, s), "cudaEventRecord"); }
    Result<double> ms() const;   // waits for the stop event

private:
    cudaEvent_t a_ = nullptr, b_ = nullptr;
};

}  // namespace nibbler::gpu
