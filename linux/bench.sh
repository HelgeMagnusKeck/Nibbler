#!/bin/bash
# Runs the repo's own benchmarks (tools/appbench.py, tools/prosebench.py) against the Linux build with the settings
# BENCHMARKS.md gives for each 2026-12-17 run, each run twice. On the host (docker and nvidia-smi only), a work folder
# NIBBLER_WORK (default ~/nibbler) mounted as /work in the container, laid out as:
#   src/     this tree (or any folder under the work folder: the script uses the tree it is in), built in build/main
#   models/  linux/fetch-models.sh models (NVIDIA's checkpoint, the drafter, the dense_w4 side file)
#   app/     the Nibbler App's sources: tools/appbench.py reads its src/server/BenchmarkSamples.cpp
# Results go to <work>/bench (BENCH_DIR): one JSON per run, the server logs, nvidia-smi samples (*.gpu.csv) every second.
# Usage: linux/bench.sh [run ...]   runs: write read atonce defaults (default: all); REPS=2, PORT=8085, BENCH_DIR=bench
set -u
W=${NIBBLER_WORK:-$HOME/nibbler}; B=${BENCH_DIR:-bench}; OUT=$W/$B
here=$(cd "$(dirname "$0")/.." && pwd); T=/work/${here#"$(cd "$W" && pwd)"/}; mkdir -p "$OUT"; REPS=${REPS:-2}; IMG=${IMG:-nibbler-build:cuda13.5.1}; PORT=${PORT:-8085}
WRITE="--ctx 131072 --slots 4 --prompt-chunk 16384 --prompt-gdnc --copy-wide 128 --qsa-key16"
PREFILL="--ctx 1048576 --slots 4 --kv8 --prompt-k8-min 0 --prompt-chunk 16384 --prompt-r16 --prompt-gdnc --prompt-a16 --copy-wide 128 --qsa-key16 --snap-stride 8192"
ATONCE="${PREFILL/--slots 4/--slots 8}"
DEFAULTS="--ctx 196608 --slots 8"

start() {  # name, flags
  docker rm -f nibbler-server >/dev/null 2>&1
  docker run -d --name nibbler-server --gpus all --network host --ulimit memlock=-1 --shm-size 1g \
    -v "$W":/work $IMG $T/build/main/bin/nibbler --models /work/models --port $PORT --host 0.0.0.0 $2 >/dev/null
  for i in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; sleep 1; done
  echo "$(date -Is) $1 server up after ${i}s: $2" | tee -a "$OUT/log.txt"
  docker logs nibbler-server 2>&1 | grep -iE 'device|kv|pool|block|ready' | head -20 > "$OUT/$1.startup.txt"
  free -g | sed -n 2p >> "$OUT/$1.startup.txt"
}
stop() { docker stop -t 30 nibbler-server >/dev/null; docker logs nibbler-server > "$OUT/$1.server.log" 2>&1; docker rm nibbler-server >/dev/null; }
py() { docker run --rm --network host -v "$W":/work $IMG python3 -I "$@"; }
gpu_on() { nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader -l 1 > "$OUT/$1.gpu.csv" & GPUPID=$!; }
gpu_off() { kill $GPUPID 2>/dev/null; wait $GPUPID 2>/dev/null; }

runs=${*:-write read atonce defaults}
for rep in $(seq "$REPS"); do
  for r in $runs; do
    n=$r-$rep
    case $r in
      write)    start $n "$WRITE";    gpu_on $n; py $T/tools/appbench.py /work/app $PORT /work/$B/$n.json write > "$OUT/$n.txt" 2>&1 ;;
      read)     start $n "$PREFILL";  gpu_on $n; py $T/tools/appbench.py /work/app $PORT /work/$B/$n.json read > "$OUT/$n.txt" 2>&1 ;;
      atonce)   start $n "$ATONCE";   gpu_on $n; py $T/tools/appbench.py /work/app $PORT /work/$B/$n.json atonce > "$OUT/$n.txt" 2>&1
                py $T/tools/prosebench.py $PORT /work/$B/prose-$rep.json > "$OUT/prose-$rep.txt" 2>&1 ;;
      defaults) start $n "$DEFAULTS"; gpu_on $n; py $T/tools/appbench.py /work/app $PORT /work/$B/$n.json write,read,atonce 5 4,8,16,32,64,128,192 > "$OUT/$n.txt" 2>&1 ;;
    esac
    gpu_off; stop $n
    echo "$(date -Is) $n done: $(tail -1 "$OUT/$n.txt")" | tee -a "$OUT/log.txt"
    { dmesg 2>/dev/null || sudo -n dmesg 2>/dev/null; } | grep -iE 'xid|requires reset' | tail -3 >> "$OUT/log.txt"
  done
done
echo BENCH-DONE | tee -a "$OUT/log.txt"
