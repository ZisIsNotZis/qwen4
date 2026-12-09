#!/usr/bin/env bash
# Basalt: can idle conversations be parked instead of lost?  20 sessions x 32K = 640K positions
# against a 524288-cell pool, so at least five conversations must leave the pool between turns.
# Single variable: --conversation-cache-mib (0 = off, the shipped default).  FINDINGS.md §4.
set -u
cd "$(dirname "$0")/.."
B="--kv int8 --max-context 65536 --max-running 8 --prefill 8192 --checkpoint-pool-mib 1024"
for C in 0 8192; do
  echo "=== conversation-cache $C MiB  $(date +%H:%M:%S)"
  timeout 1200 ./bench.py --label "park$C" --flags "$B --conversation-cache-mib $C" --scen conv20 2>&1 | tail -5
  pkill -f serve.server 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 4
done
