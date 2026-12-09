#!/usr/bin/env bash
# Basalt ladder, step 10: the two capacity/saturation points the goal asks about.
#   1. a single 128 K session (1.3 GiB of KV) -- longer than the stated 64 K ceiling
#   2. 16 concurrent streams at 8 K (0.5 GiB) -- is 8 slots the saturation point or just the default?
set -u
cd "$(dirname "$0")/.."
./bench.py --label bs_1x128k --flags "--kv int8 --prefill 8192 --max-context 131072 --max-running 1" \
  --scen c1_128k
./bench.py --label bs_16x8k --flags "--kv int8 --prefill 8192 --max-context 8192 --max-running 16" \
  --scen c16_short
echo "== done"
