#!/usr/bin/env bash
# Basalt 0.7.1 @03718b9：新 build 的规范测量。--ram-reserve-mib 4096 是必需项：
# 新的 auto expert cache 在 26 GB RAM 的机器上会把 VRAM 填满，KV 池 map 失败。
set -u
cd "$(dirname "$0")/.."
F="--kv int8 --max-context 65536 --max-running 8 --prefill 8192 --checkpoint-pool-mib 1024 --ram-reserve-mib 4096"
run() { echo "=== $1 $(date +%H:%M:%S)"; timeout 900 ./bench.py --label "$1" --flags "$2" --scen "$3" 2>&1 | tail -7
  pkill -f "serve[.]server" 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 4; }
run nb_conv  "$F" "conv4t,resume"
run nb_short "$F" "c8_short,c16_short"
run nb_1lane "--kv int8 --max-context 131072 --max-running 1 --prefill 8192 --checkpoint-pool-mib 1024 --ram-reserve-mib 4096" "c1_128k,c1_64k"
