// startup.cu - where the engine start's allocation steps spend their time, and which of them overlap (lever 38):
// the device block (one cudaMalloc, then a cudaMemset so Windows commits every page, gpu::Arena::create), the pinned
// mapped tables (one cudaHostAlloc of ~20 GiB, the loader's first step) and the pinned snapshot pool (~9.7 GiB, the
// engine's buffers step), in the engine's order or with the block's memset left running while the host pins.
//
// usage: lab_startup serial  <block GiB> <tables GiB> <snapshots GiB>   malloc, memset, sync; then each pinning
//        lab_startup overlap <block GiB> <tables GiB> <snapshots GiB>   malloc, memset; the pinning; then the sync
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>

#include "lab/common/lab.h"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }
constexpr double kGiB = 1073741824.0;

void line(const char* what, double ms) { std::printf("RESULT %-44s | %8.0f ms\n", what, ms); }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::printf("usage: lab_startup serial|overlap <block GiB> <tables GiB> <snapshots GiB>\n");
        return 2;
    }
    const bool overlap = std::strcmp(argv[1], "overlap") == 0;
    const size_t block = static_cast<size_t>(std::atof(argv[2]) * kGiB) & ~size_t(4095);
    const size_t tables = static_cast<size_t>(std::atof(argv[3]) * kGiB) & ~size_t(4095);
    const size_t snaps = static_cast<size_t>(std::atof(argv[4]) * kGiB) & ~size_t(4095);
    // The engine's flags (gpu::start): spin wait, mapped host memory; then the context.
    CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost));
    auto t = Clock::now();
    CK(cudaFree(nullptr));
    line("context", ms_since(t));

    const auto all = Clock::now();
    void* dev = nullptr;
    t = Clock::now();
    CK(cudaMalloc(&dev, block));
    line("cudaMalloc of the block", ms_since(t));
    t = Clock::now();
    CK(cudaMemset(dev, 0, block));
    line("cudaMemset call", ms_since(t));
    if (!overlap) {
        t = Clock::now();
        CK(cudaDeviceSynchronize());
        line("cudaDeviceSynchronize after the memset", ms_since(t));
    }
    void* host_tables = nullptr;
    void* host_snaps = nullptr;
    t = Clock::now();
    if (tables) CK(cudaHostAlloc(&host_tables, tables, cudaHostAllocMapped | cudaHostAllocPortable));
    line("cudaHostAlloc of the tables", ms_since(t));
    t = Clock::now();
    if (snaps) CK(cudaHostAlloc(&host_snaps, snaps, cudaHostAllocMapped | cudaHostAllocPortable));
    line("cudaHostAlloc of the snapshot pool", ms_since(t));
    if (overlap) {
        t = Clock::now();
        CK(cudaDeviceSynchronize());
        line("cudaDeviceSynchronize after the pinning", ms_since(t));
    }
    const double total = ms_since(all);
    std::printf("RESULT %-44s | %8.0f ms | block %.2f GiB, tables %.2f GiB, snapshots %.2f GiB\n",
                overlap ? "all, memset beside the pinning" : "all, one after another", total, block / kGiB,
                tables / kGiB, snaps / kGiB);
    // The memset reached every page: a read of the last word says so (a wrong result would mean it never ran).
    uint32_t last = 1;
    CK(cudaMemcpy(&last, static_cast<char*>(dev) + block - 4, 4, cudaMemcpyDeviceToHost));
    if (last != 0) {
        std::printf("FAIL: the block's last word is %u after the memset\n", last);
        return 1;
    }
    if (host_snaps) CK(cudaFreeHost(host_snaps));
    if (host_tables) CK(cudaFreeHost(host_tables));
    CK(cudaFree(dev));
    return 0;
}
