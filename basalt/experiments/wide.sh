#!/usr/bin/env bash
# Basalt: the two edges the 8x64K default cannot reach -- one 128K lane, and 16 lanes x 32K.
# Each is its own start because both change the slot/KV shape, not a knob.
set -u
cd "$(dirname "$0")/.."
echo "=== 1 lane x 128K  $(date +%H:%M:%S)"
timeout 900 ./bench.py --label fin128k --flags "--kv int8 --max-context 131072 --max-running 1 --prefill 8192 --checkpoint-pool-mib 1024" --scen c1_128k,c1_64k 2>&1 | tail -4
pkill -f serve.server 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 4
echo "=== 16 lanes x 32K  $(date +%H:%M:%S)"
timeout 900 ./bench.py --label fin16x32k --flags "--kv int8 --max-context 32768 --max-running 16 --prefill 8192 --checkpoint-pool-mib 1024" --scen c16_32k 2>&1 | tail -4
pkill -f serve.server 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 4
