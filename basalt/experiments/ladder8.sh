#!/usr/bin/env bash
# Basalt ladder, step 8: the start.sh defaults themselves.  Step 5 blamed the KV pool for the
# 8x32K OOM, but a smoke test of start.sh (which adds --prefill 8192) came up with
# "slots 8 x up to 32768" and KV 3.8 GiB.  So the staging buffer, not the pool, may have been
# the blocker.  Measure the defaults, and retry 2x64K with the same flag.
set -u
cd "$(dirname "$0")/.."
DEF="--kv int8 --ple-io direct --prefill 8192 --vram-reserve-mib 700 --ram-reserve-mib 2048 --checkpoint-pool-mib 4096"
./bench.py --label bs_8x32k_def --flags "$DEF --max-context 32768 --max-running 8" \
  --scen c8_short,c8_32k
./bench.py --label bs_2x64k_p8k --flags "$DEF --max-context 65536 --max-running 2" \
  --scen c1_64k
echo "== done"
