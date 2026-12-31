// stream.cpp - stream, graph, done word and timer (stream.h).
#include "sdk/nvidia/stream.h"

#include "sdk/nvidia/platform.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "sdk/sys/linux.h"
#endif

#include <chrono>

namespace nibbler::gpu {

Result<Stream> Stream::create(int priority) {
    Stream s;
    NIBBLER_CUDA(cudaStreamCreateWithPriority(&s.s_, cudaStreamNonBlocking, priority));
    return s;
}

Stream::~Stream() {
    if (s_) cudaStreamDestroy(s_);
}

Result<> Stream::sync() const { return check(cudaStreamSynchronize(s_), "cudaStreamSynchronize"); }

Result<> Graph::begin(cudaStream_t stream) {
    return check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
}

Result<Graph> Graph::finish(cudaGraph_t graph, cudaStream_t stream) {
    Graph out;
    cudaGraphInstantiateParams params{};
    params.flags = cudaGraphInstantiateFlagUpload;
    params.uploadStream = stream;
    cudaError_t e = cudaGraphGetNodes(graph, nullptr, &out.nodes_);
    if (e == cudaSuccess) e = cudaGraphInstantiateWithParams(&out.exec_, graph, &params);
    cudaGraphDestroy(graph);
    NIBBLER_TRY(check(e, "cudaGraphInstantiateWithParams"));
    if (params.result_out != cudaGraphInstantiateSuccess)
        return fail("graph instantiation failed (result {})", static_cast<int>(params.result_out));
    return out;
}

Graph::~Graph() {
    if (exec_) cudaGraphExecDestroy(exec_);
}

Result<DoneWord> DoneWord::create(Arena& arena) {
    DoneWord w;
    auto span = arena.mapped(64, "control: done word");
    if (!span) return std::unexpected(span.error());
    w.span_ = *span;
    w.reset(0);
    return w;
}

Result<> DoneWord::wait(uint32_t seq, cudaStream_t stream, double timeout_ms, bool naps) const {
    const auto start = std::chrono::steady_clock::now();
    bool resting = false;
    for (uint32_t spins = 1;; ++spins) {
        if (load() == seq) return {};
        if (naps && !resting && (spins & 0x3FF) == 0)
            resting = std::chrono::steady_clock::now() - start > std::chrono::milliseconds(20);
        if (resting) {
            platform::nap();
        } else {
#ifdef _WIN32
            YieldProcessor();
#else
            sys::cpu_pause();
#endif
        }
        if ((spins & (resting ? 0xFF : 0xFFFF)) == 0) {
            cudaError_t e = cudaStreamQuery(stream);
            if (e != cudaSuccess && e != cudaErrorNotReady) return check(e, "waiting for the done word");
            if (e == cudaSuccess && load() != seq)
                return fail("the stream is idle but the done word is {} instead of {}", load(), seq);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (ms > timeout_ms) return fail("done word {} not seen after {:.0f} ms (it holds {})", seq, ms, load());
        }
    }
}

Result<EventTimer> EventTimer::create() {
    EventTimer t;
    NIBBLER_CUDA(cudaEventCreate(&t.a_));
    NIBBLER_CUDA(cudaEventCreate(&t.b_));
    return t;
}

EventTimer::~EventTimer() {
    if (a_) cudaEventDestroy(a_);
    if (b_) cudaEventDestroy(b_);
}

Result<double> EventTimer::ms() const {
    NIBBLER_CUDA(cudaEventSynchronize(b_));
    float ms = 0;
    NIBBLER_CUDA(cudaEventElapsedTime(&ms, a_, b_));
    return static_cast<double>(ms);
}

}  // namespace nibbler::gpu
