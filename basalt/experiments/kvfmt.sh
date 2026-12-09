#!/usr/bin/env bash
# Basalt: does a smaller KV cell buy throughput?  int8 = 1056 B/cell (the baseline),
# k8v4 = 816 B, nvfp4 ~ half of int8.  Freed KV VRAM goes to the expert cache, so the question is
# whether 8x64K decode/prefill moves.  Single variable: --kv.  c8_64k_x first (provably cold).
# FINDINGS.md §8.5.
set -u
cd "$(dirname "$0")/.."
B="--max-context 65536 --max-running 8 --prefill 8192 --checkpoint-pool-mib 1024"
for KV in k8v4 nvfp4; do
  echo "=== kv $KV  $(date +%H:%M:%S)"
  timeout 900 ./bench.py --label "kvfmt_$KV" --flags "$B --kv $KV" --scen c8_64k_x,conv4t,c1_short 2>&1 | tail -7
  pkill -f serve.server 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 4
done
