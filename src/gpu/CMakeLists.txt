# The GPU component: device and process start-up, the arena (share block + mapped host memory) with its placement
# check, stream/graph/PDL helpers, the mapped done word. CUDA runtime and Win32 only.
find_package(CUDAToolkit REQUIRED)
add_library(fp4_gpu STATIC
    device.cpp
    counters.cpp
    arena.cpp
    stream.cpp
    kernels.cu
    result.h
    gpu.h
    arena.h
    stream.h
    kernels.h
    kernels.cuh
)
target_link_libraries(fp4_gpu PUBLIC CUDA::cudart_static)
if(WIN32)
    target_link_libraries(fp4_gpu PUBLIC pdh dxgi powrprof advapi32)
endif()
