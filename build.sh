#!/bin/bash
# Builds the server and its kernels on Linux with GCC 14 and Ninja, for the processor of this computer. Kernels for
# NVIDIA GPUs also need CUDA 13.0.
#
# usage: build.sh <build name> [kernels=<name>+<name>...] [target ...]
#   build name   a folder under the build root; builds with different names can run at the same time
#   kernels      folders under kernels/ joined with +, or none; without it every kernel that is there
#   target       Ninja targets; none builds everything
# The programs land in <build root>/<build name>/bin, the kernel files in bin/kernels. The build root is build/ in this
# folder; for a folder on a Windows drive seen from WSL (/mnt/c/...) it is ~/nibbler-build/<this folder's name>/, since
# compiling into a Windows drive from WSL is several times slower. NIBBLER_BUILD_ROOT names another one.
#
# CUDA_DIR names the CUDA toolkit (/usr/local/cuda-13.0: driver 580 and newer run what it builds); where there is none,
# or with CUDA_DIR=none, the kernels for NVIDIA GPUs are left out. NIBBLER_CXX names the compiler (g++-14).
# NIBBLER_CMAKE_ARGS: more cmake options, e.g. -DNIBBLER_RELEASE=ON
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "usage: build.sh <build name> [kernels=<name>+<name>...] [target ...]" >&2
    exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
name=$1
shift
kernels=all
if [[ ${1:-} == kernels=* ]]; then
    kernels=${1#kernels=}
    shift
fi

cuda=${CUDA_DIR:-/usr/local/cuda-13.0}
if [ "$cuda" != none ] && [ ! -x "$cuda/bin/nvcc" ]; then
    if [ -n "${CUDA_DIR:-}" ]; then
        echo "there is no CUDA toolkit in CUDA_DIR, $cuda" >&2
        exit 1
    fi
    echo "CUDA 13.0 not found in $cuda: the kernels for NVIDIA GPUs are left out. For them install" \
        "cuda-minimal-build-13-0 from NVIDIA's apt repository, or set CUDA_DIR" >&2
    cuda=none
fi
cxx=${NIBBLER_CXX:-g++-14}
if ! command -v "$cxx" >/dev/null; then
    echo "$cxx not found: install g++-14, or set NIBBLER_CXX" >&2
    exit 1
fi

if [ -n "${NIBBLER_BUILD_ROOT:-}" ]; then
    build_root=$NIBBLER_BUILD_ROOT
elif [[ $root == /mnt/[a-z]/* ]]; then
    build_root=$HOME/nibbler-build/$(basename "$root")
else
    build_root=$root/build
fi
b=$build_root/$name
mkdir -p "$b"

# WSL appends Windows' PATH; cmake would look for every tool and library in those folders, each a slow round trip to
# Windows, and nothing there is of use here.
PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/mnt/[a-z]/' | paste -sd:)
export CXX=$cxx
with_cuda=(-DNIBBLER_CUDA=OFF)
if [ "$cuda" != none ]; then
    export CUDA_PATH=$cuda CUDAToolkit_ROOT=$cuda CUDACXX=$cuda/bin/nvcc PATH=$cuda/bin:$PATH
    with_cuda=(-DNIBBLER_CUDA=ON "-DCMAKE_CUDA_HOST_COMPILER=$cxx")
fi
# shellcheck disable=SC2086
if ! cmake -S "$root" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DNIBBLER_KERNELS=$kernels" \
        "${with_cuda[@]}" ${NIBBLER_CMAKE_ARGS:-} >"$b/configure.log" 2>&1; then
    cat "$b/configure.log"
    exit 1
fi
if [ $# -gt 0 ]; then
    cmake --build "$b" --target "$@"
else
    cmake --build "$b"
fi
echo "build.sh: programs in $b/bin"
