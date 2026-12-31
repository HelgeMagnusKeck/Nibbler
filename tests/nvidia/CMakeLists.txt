# nvidia_tests: the SDK's helpers for NVIDIA GPUs on a real one: the device's start, memory, streams, a captured graph and the done
# word. Not part of tests/run.py, whose tests need no GPU.
set(CMAKE_CUDA_ARCHITECTURES "120-real;121-real")
add_executable(nvidia_tests nvidia_tests.cpp chain.cu)
target_link_libraries(nvidia_tests PRIVATE nib_nvidia)
