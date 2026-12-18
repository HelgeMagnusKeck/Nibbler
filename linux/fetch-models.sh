#!/bin/bash
# Downloads the model files installer/models.json lists, the way installer/install.ps1 does on Windows: each from
# https://huggingface.co/<repo>/resolve/<commit>/<path>, resumable, then size and sha256 checked.
# Usage: linux/fetch-models.sh <models root> [checkpoint: nvidia (default, as the installer) | radixark]
#   nvidia:   <root>/qwen4-nvfp4 (NVIDIA's 4 shards), dflash2, w4  - what the server runs
#   radixark: <root>/qwen4-nvfp4 (RadixArk's 11 shards) only        - what the tests' fixtures are made for
set -euo pipefail
root=${1:?models root}; ck=${2:-nvidia}; here=$(cd "$(dirname "$0")/.." && pwd)
python3 -I - "$here/installer/models.json" "$ck" > "$root.list.tmp" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])); ck = sys.argv[2]
choice = [c for c in m["checkpoints"]["choices"] if c["id"] == ck][0]["files"]
files = choice + ([f for f in m["files"] if f["dir"] != "qwen4-nvfp4"] if ck == "nvidia" else [])
for f in files:
    s = f["source"]
    print(f["dir"], f["name"], s["repo"], s["commit"], s["path"], f["size"], f["sha256"])
PY
bad=0
while read -r dir name repo commit path size sha; do
  mkdir -p "$root/$dir"; out="$root/$dir/$name"
  for try in 1 2 3 4 5; do
    [ "$(stat -c %s "$out" 2>/dev/null || echo 0)" = "$size" ] && break
    curl -sfL -C - --retry 5 -o "$out" "https://huggingface.co/$repo/resolve/$commit/$path" || sleep 5
  done
  if [ "$(sha256sum "$out" | cut -d' ' -f1)" = "$sha" ]; then echo "OK   $dir/$name"; else echo "BAD  $dir/$name"; bad=1; fi
done < "$root.list.tmp"
rm -f "$root.list.tmp"; exit $bad
