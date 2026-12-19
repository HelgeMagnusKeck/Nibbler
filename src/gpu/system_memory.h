// system_memory.h - what Windows says about the GPU's memory share and the RAM, as plain numbers: gpu::system_memory()
// reads them (DXGI, the GPU memory counters, GlobalMemoryStatusEx), the start's memory plan (src/engine/memplan.h)
// works on them, and its tests make them up. No CUDA and no Windows headers here.
#pragma once

#include <cstdint>

namespace fp4 {

struct SystemMemory {
    uint64_t share = 0;            // DXGI DedicatedVideoMemory of the NVIDIA adapter: the GPU share (carve-out)
    uint64_t share_used = 0;       // all processes' Dedicated Usage of the adapter
    uint64_t shared_segment = 0;   // DXGI SharedSystemMemory: the Windows RAM the GPU can map. Pinned host memory
                                   // lives there (src/gpu README: the shared counter grows by the mapped bytes), so
                                   // it bounds what the start can pin. 0: unknown
    uint64_t shared_used = 0;      // all processes' Shared Usage of the adapter
    uint64_t ram_total = 0;        // the RAM Windows has (ullTotalPhys): the modules less the GPU share
    uint64_t ram_free = 0;         // what Windows can hand over now (ullAvailPhys)
    uint64_t ram_installed = 0;    // the memory modules (GetPhysicallyInstalledSystemMemory); 0: unknown
};

}  // namespace fp4
