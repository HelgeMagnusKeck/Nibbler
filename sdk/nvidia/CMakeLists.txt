# The helpers for NVIDIA GPUs, on CUDA: starting the device, the arena, address ranges mapped on demand, streams, graphs, the done word.
# Host code only; kernels.cuh and philox.cuh are for a kernel's own .cu files, compiled for its architectures.
if(WIN32)
    set(platform device_windows.cpp)
else()
    set(platform device_linux.cpp)
endif()
add_library(nib_nvidia STATIC device.cpp ${platform} arena.cpp stream.cpp vmm.cpp
    device.h platform.h arena.h stream.h vmm.h kernels.cuh philox.cuh)
target_link_libraries(nib_nvidia PUBLIC nib_api CUDA::cudart_static)
if(WIN32)
    target_link_libraries(nib_nvidia PUBLIC pdh dxgi powrprof advapi32)
endif()
