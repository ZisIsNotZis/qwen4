#!/usr/bin/env bash
# Basalt 8x64K: find (a) the checkpoint-pool ceiling that still starts, (b) the prompt-chunk
# ceiling, (c) a duplicate of the winner to measure this config's own run-to-run spread.
# c8_64k_x is always the first scenario: it is the prefill-dominated, provably cold one.
# FINDINGS.md §3.2 / §5.
set -u
cd "$(dirname "$0")/.."
B="--kv int8 --max-context 65536 --max-running 8"
run() { echo "=== $1  $(date +%H:%M:%S)"
  timeout 700 ./bench.py --label "$1" --flags "$B $2" --scen c8_64k_x 2>&1 | tail -4
  pkill -f serve.server 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 4; }
run cp2048_p8k "--prefill 8192  --checkpoint-pool-mib 2048"
run cp1024_p16k "--prefill 16384 --checkpoint-pool-mib 1024"
run cp1024_p8k_b "--prefill 8192 --checkpoint-pool-mib 1024"
