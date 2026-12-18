#!/bin/bash
# Builds the Linux port inside the nibbler-build container: build/<name> under the source folder.
#   docker run --rm --gpus all -v ~/nibbler:/work nibbler-build:cuda13.5.1 /work/src/linux/build.sh main [components] [targets]
set -e
name=${1:-main}; comp=${2:-all}; shift 2 2>/dev/null || shift $#
src=$(cd "$(dirname "$0")/.." && pwd)
b=$src/build/$name
mkdir -p "$b"
cmake -S "$src" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DFP4_COMPONENTS=$comp" > "$b/configure.log" 2>&1 || { cat "$b/configure.log"; exit 1; }
cmake --build "$b" ${1:+--target "$@"}
