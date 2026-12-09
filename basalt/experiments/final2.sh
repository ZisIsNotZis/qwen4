#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
F="--kv int8 --max-context 65536 --max-running 8 --prefill 8192 --checkpoint-pool-mib 1024 --ram-reserve-mib 4096 --vram-reserve-mib 400"
run() { echo "=== $1 $(date +%H:%M:%S)"; timeout 900 ./bench.py --label "$1" --flags "$2" --scen "$3" 2>&1 | tail -7
  pkill -f "serve[.]server" 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 4; }
run f2_solo  "$F" "c1_short,copy1,c1_32k"
run f2_64k   "$F" "c8_64k_x,c8_32k"
run f2_conv  "$F" "conv4t,resume"
run f2_short "$F" "c8_short,c16_short"
run f2_1lane "--kv int8 --max-context 131072 --max-running 1 --prefill 8192 --checkpoint-pool-mib 1024 --ram-reserve-mib 4096 --vram-reserve-mib 400" "c1_128k,c1_64k"
