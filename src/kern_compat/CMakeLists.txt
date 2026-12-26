cmake_minimum_required(VERSION 3.28)
project(nibbler_kern_compat LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../..)
find_package(CUDAToolkit REQUIRED)

add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-O2> $<$<COMPILE_LANGUAGE:CXX>:-march=native> $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CXX>:-fvisibility=hidden>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3> $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden>
)

add_library(nibbler_kern_sm120_compat SHARED
    sm120/plugin_sm120.cpp
    sm120/hc/hc_compat.cu sm120/hc/chunk.cu sm120/hc/e4m3.cu
    sm120/ple/ple.cu
    sm120/moe/moe.cu
    sm120/moe/layout_sm120.cpp
    sm120/moe/prod8_expand_sm120.cu
)
set_target_properties(nibbler_kern_sm120_compat PROPERTIES CUDA_ARCHITECTURES "120a-real")
target_link_libraries(nibbler_kern_sm120_compat PRIVATE CUDA::cudart)

add_library(nibbler_kern_sm89 SHARED
    sm89/plugin_sm89.cpp
    sm89/convert_sm89.cu
    sm89/engine_helpers_sm89.cu
    sm89/prod/prod.cu sm89/prod/layout.cpp sm89/prod/k8.cu sm89/prod/k8tma_stub.cpp sm89/prod/mx8.cu sm89/prod/sc5.cu
    sm89/hc/hc_compat.cu sm89/hc/chunk.cu sm89/hc/e4m3.cu
    sm89/ple/ple.cu
    sm89/gdn/gdn.cu
    sm89/qsa/qsa.cu
    sm89/moe/moe.cu
    sm89/head/head.cu sm89/head/head2.cu
)
set_target_properties(nibbler_kern_sm89 PROPERTIES CUDA_ARCHITECTURES "89-real")
target_link_libraries(nibbler_kern_sm89 PRIVATE CUDA::cudart)

add_library(fp4_kern_compat_loader STATIC loader.cpp)
target_link_libraries(fp4_kern_compat_loader PUBLIC ${CMAKE_DL_LIBS} CUDA::cudart)

add_executable(test_dual_plugins test_dual_plugins.cpp)
target_link_libraries(test_dual_plugins PRIVATE fp4_kern_compat_loader)

add_executable(test_dual_graph test_dual_graph.cpp)
target_link_libraries(test_dual_graph PRIVATE fp4_kern_compat_loader)
