#!/bin/bash
# Runs the repo's test programs (each prints what it checked and exits 0 or 1) one after another, GPU programs one
# at a time as AGENTS.md asks. Inside the nibbler-build container:
#   docker run --rm --gpus all -v ~/nibbler:/work -e NIBBLER_MODELS=/work/models nibbler-build:cuda13.5.1 /work/src/linux/run-tests.sh [filter]
src=$(cd "$(dirname "$0")/.." && pwd); bin=$src/build/main/bin; out=${OUT:-/work/test-logs}; mkdir -p "$out"
M=${NIBBLER_MODELS:-/work/models}; MD=$M/qwen4-nvfp4
# The kernel/forward fixtures and the Basalt goldens are made for the repo's development checkpoint, RadixArk's
# NVFP4 (11 shards, devdirs.h), not NVIDIA's 4-shard one the server uses by default: point the tests at a copy of it.
R=${NIBBLER_RADIXARK:-/work/models-radixark/qwen4-nvfp4}
[ -z "${NIBBLER_MODEL_DIR:-}" ] && [ -d "$R" ] && export NIBBLER_MODEL_DIR=$R
export NIBBLER_MODELS=$M
cd "$src"
runs=(
  "json_tests" "text_tests $MD" "chat_tests $MD" "media_tests" "net_tests" "server_tests" "engine_mrope_tests" "engine_routes_tests"
  "gpu_basics" "kern_prod_tests" "kern_moe_tests" "kern_gdn_tests" "kern_hc_tests" "kern_head_tests" "kern_head2_tests"
  "kern_ple_tests" "kern_qsa_tests check" "kern_draft_tests" "k8_tests" "moe8_tests" "vision_kernels"
  "load_tensors" "load_placement" "vision_tower"
  "forward_tests ref" "forward_tests golden" "forward_tests greedy" "forward_tests window" "forward_tests drafted"
  "forward_tests prompt identity" "forward_tests cache identity" "forward_tests parallel identity" "forward_tests think"
  "tree_tests" "spec_tests stat" "spec_tests draw" "spec_tests engine" "prompt_long_tests" "engine_wide_tests"
  "engine_salt_tests" "engine_hostcache_tests copy" "engine_hostcache_tests identity"
  "engine_media_tests --model-dir $MD --w4-file $M/w4/dense-nvfp4.safetensors" "vision_tests t2"
)
printf '%-55s %6s %8s  %s\n' test exit seconds "last line" > "$out/summary.txt"
for r in "${runs[@]}"; do
  [ -n "$1" ] && [[ "$r" != *$1* ]] && continue
  name=$(echo "$r" | awk '{print $1"_"$2"_"$3}' | tr -c 'A-Za-z0-9_\n' '_' | sed 's/_*$//')
  t0=$(date +%s%N)
  timeout 900 $bin/$r > "$out/$name.log" 2>&1; rc=$?
  dt=$(awk -v a="$t0" -v b="$(date +%s%N)" 'BEGIN{printf "%.1f", (b-a)/1e9}')
  printf '%-55s %6s %8.1f  %s\n' "$r" "$rc" "$dt" "$(grep -v '^\s*$' "$out/$name.log" | tail -1 | cut -c1-110)" | sed "s|$M|<models>|g" >> "$out/summary.txt"
  tail -1 "$out/summary.txt"
done
echo ALL-DONE >> "$out/summary.txt"
