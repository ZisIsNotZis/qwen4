#!/usr/bin/env bash
# Basalt: does the checkpoint pool size change multi-turn reuse?  3 turns per conversation,
# the pool holds 2 checkpoints per slot at 1024 MiB and ~4 at 2048.  Single variable: the pool.
# FINDINGS.md §4.
set -u
cd "$(dirname "$0")/.."
B="--kv int8 --max-context 65536 --max-running 8 --prefill 8192"
for C in 1024 2048; do
  echo "=== pool $C  $(date +%H:%M:%S)"
  timeout 900 ./bench.py --label "cp${C}_conv3" --flags "$B --checkpoint-pool-mib $C" --scen conv3 2>&1 | tail -6
  pkill -f serve.server 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 4
done
