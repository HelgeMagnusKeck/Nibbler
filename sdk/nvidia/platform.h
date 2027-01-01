// platform.h - internal to sdk/nvidia: what device.cpp and arena.cpp need from the system they run on. device_windows.cpp
// and device_linux.cpp implement it, together with the functions of device.h that are the system's alone.
#pragma once

#include "sdk/nvidia/device.h"

namespace nibbler::gpu::platform {

// Fills in share_bytes, share_used and unified_memory.
Result<> read_share(DeviceInfo& d);

// Where those numbers come from, for a log.
const char* share_source(const DeviceInfo& d);

// Asks the system to stay awake and to run the process at full speed as long as it runs. A system that refuses is no
// reason not to start. Linux: nothing to do.
void stay_fast();

// Gpu::keep_display. Linux: nothing to do.
void keep_display(bool on, int32_t linger_s);

// Sleeps for about half a millisecond: for waits that last many of them.
void nap();

// The memory cudaMalloc takes from, now.
struct Pool {
    uint64_t total = 0, free = 0;
    bool unified = false;
};
Result<Pool> memory_pool();

// system_memory() as it is now.
Result<SystemMemory> read_memory();

}  // namespace nibbler::gpu::platform
