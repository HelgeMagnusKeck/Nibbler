// stream.cpp - stream, graph, done word, event timer, read probe.
#include "src/gpu/stream.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <chrono>

#include "src/gpu/kernels.h"

namespace fp4::gpu {

Result<Stream> Stream::create(int priority) {
    Stream s;
    FP4_CUDA(cudaStreamCreateWithPriority(&s.s_, cudaStreamNonBlocking, priority));
    return s;
}

Stream::~Stream() {
    if (s_) cudaStreamDestroy(s_);
}

Result<void> Stream::sync() const { return check(cudaStreamSynchronize(s_), "cudaStreamSynchronize"); }

Result<void> Graph::begin(cudaStream_t stream) {
    return check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
}

Result<Graph> Graph::finish(cudaGraph_t graph, cudaStream_t stream) {
    Graph out;
    size_t n = 0;
    cudaError_t e = cudaGraphGetNodes(graph, nullptr, &n);
    cudaGraphInstantiateParams params{};
    params.flags = cudaGraphInstantiateFlagUpload;
    params.uploadStream = stream;
    if (e == cudaSuccess) e = cudaGraphInstantiateWithParams(&out.exec_, graph, &params);
    cudaGraphDestroy(graph);
    FP4_TRY(check(e, "cudaGraphInstantiateWithParams"));
    if (params.result_out != cudaGraphInstantiateSuccess)
        return fail("graph instantiation failed (result {})", static_cast<int>(params.result_out));
    out.nodes_ = n;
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

Result<void> DoneWord::wait(uint32_t seq, cudaStream_t stream, double timeout_ms) const {
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t spins = 1;; ++spins) {
        if (load() == seq) return {};
#ifdef _WIN32
        YieldProcessor();
#else
        sys::cpu_pause();
#endif
        if ((spins & 0xFFFF) == 0) {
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
    FP4_CUDA(cudaEventCreate(&t.a_));
    FP4_CUDA(cudaEventCreate(&t.b_));
    return t;
}

EventTimer::~EventTimer() {
    if (a_) cudaEventDestroy(a_);
    if (b_) cudaEventDestroy(b_);
}

Result<double> EventTimer::ms() const {
    FP4_CUDA(cudaEventSynchronize(b_));
    float ms = 0;
    FP4_CUDA(cudaEventElapsedTime(&ms, a_, b_));
    return static_cast<double>(ms);
}

Result<double> read_gbps(const void* p, size_t bytes, cudaStream_t stream, int reps) {
    auto timer = EventTimer::create();
    if (!timer) return std::unexpected(timer.error());
    double best = 1e30;
    for (int r = 0; r <= reps; ++r) {
        FP4_TRY(timer->start(stream));
        FP4_CUDA(enqueue_read(p, bytes, device().sms, stream));
        FP4_TRY(timer->stop(stream));
        auto ms = timer->ms();
        if (!ms) return std::unexpected(ms.error());
        if (r > 0) best = std::min(best, *ms);   // run 0 warms up
    }
    FP4_CUDA(cudaStreamSynchronize(stream));
    return static_cast<double>(bytes) / (best * 1e6);
}

}  // namespace fp4::gpu
