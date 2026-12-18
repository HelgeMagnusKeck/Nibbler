cmake_minimum_required(VERSION 3.28)

# One GPU: the N1X (compute capability 12.1). The 'a' target unlocks the FP4 block-scaled tensor-core instructions.
set(CMAKE_CUDA_ARCHITECTURES "121a-real" CACHE STRING "CUDA architecture" FORCE)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
# The C and C++ runtime linked in too (/MT, also for CUDA's host code): the programs need no Visual C++
# Redistributable on another laptop, only Windows' own DLLs.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

project(nibbler LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(MSVC)
# Host code: full optimisation, no RTTI, warnings are errors. /GL + /LTCG let the linker inline across files.
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:/O2> $<$<COMPILE_LANGUAGE:CXX>:/Ob3> $<$<COMPILE_LANGUAGE:CXX>:/Oi>
    $<$<COMPILE_LANGUAGE:CXX>:/Gy> $<$<COMPILE_LANGUAGE:CXX>:/Gw> $<$<COMPILE_LANGUAGE:CXX>:/GL>
    $<$<COMPILE_LANGUAGE:CXX>:/GR-> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/permissive->
    $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor> $<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/WX>)
add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
add_link_options(/LTCG /OPT:REF /OPT:ICF /INCREMENTAL:NO)
else()
# Linux port (DGX Spark, GB10, aarch64): GCC, the same intent as the MSVC flags (full optimisation, no RTTI, link-time
# optimisation is left off: nvcc's device-link step does not take GCC's LTO objects). Warnings stay warnings: GCC
# warns about other things than MSVC's /W4, and the port must not change code to please it.
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-O2> $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti> $<$<COMPILE_LANGUAGE:CXX>:-mcpu=native>
    # char is signed with MSVC (also on Arm64) and unsigned with GCC on aarch64: keep the sources' meaning
    $<$<COMPILE_LANGUAGE:CXX>:-fsigned-char> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fsigned-char>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wno-unknown-pragmas>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-unknown-pragmas>)
# The Microsoft C runtime names and MSVC intrinsics the sources use (linux/crt_compat.h, linux/include/intrin.h).
add_compile_options("SHELL:-include ${CMAKE_SOURCE_DIR}/linux/crt_compat.h")
include_directories(${CMAKE_SOURCE_DIR}/linux/include)
find_package(Threads REQUIRED)
link_libraries(Threads::Threads)
endif()
# A release build for other laptops (tools/release/build-release.ps1): no development folders compiled in
# (src/model/paths.h) and no -lineinfo, whose line tables carry the source files' full paths.
option(NIBBLER_RELEASE "Build for other laptops: no development folders, no CUDA line info" OFF)
if(NIBBLER_RELEASE)
    add_compile_definitions(NIBBLER_RELEASE)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3>)
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3> $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()
# Exact arithmetic (design A1): no contraction of a*b+c into one rounding unless the code asks for fmaf.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

# Headers are included from the project root: #include "src/text/tokenizer.h"
include_directories(${CMAKE_SOURCE_DIR})
# Code by others is listed in third_party/README.md; its headers are included from the root as well
# ("third_party/stb/stb_image.h").
find_package(CUDAToolkit REQUIRED)

include(components.cmake)
set(FP4_COMPONENTS "all" CACHE STRING "component folders joined with +, or all")
if(FP4_COMPONENTS STREQUAL "all")
    set(fp4_components ${FP4_ALL_COMPONENTS})
else()
    string(REPLACE "+" ";" fp4_components "${FP4_COMPONENTS}")
endif()
foreach(component ${fp4_components})
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/${component}/CMakeLists.txt)
        message(FATAL_ERROR "component '${component}' has no CMakeLists.txt")
    endif()
    add_subdirectory(${component})
endforeach()
