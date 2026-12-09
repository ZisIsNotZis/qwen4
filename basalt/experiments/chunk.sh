#!/usr/bin/env bash
# Basalt: what is the prompt-chunk upper bound, and does a bigger chunk buy prefill speed?
# Single variable: --prefill.  Discriminator: c8_64k_x (8 unique 64K, prefill-dominated) FIRST,
# because LONG64X8[0] starts with LONG[0] and c1_32k would leave it in the prefix cache.
# FINDINGS.md §5 / §8.6.
set -u
cd "$(dirname "$0")/.."
FLAGS_BASE="--kv int8 --max-context 65536 --max-running 8"
for P in 8192 16384 32768; do
  echo "=== prefill chunk $P  $(date +%H:%M:%S)"
  timeout 900 ./bench.py --label "chunk$P" \
    --flags "$FLAGS_BASE --prefill $P" \
    --scen c8_64k_x,c1_short,c1_32k 2>&1 | tail -14
  echo "=== exit $? $(date +%H:%M:%S)"
  pkill -f serve.server 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 3
done
