#!/usr/bin/env bash
# Is the 8x131072 start failure (FINDINGS §5.8) about the draft rings, the checkpoint pool,
# or the slot count?  One variable at a time, each group an independent start, each bounded.
# The K/V itself cannot be it: the pool is elastic and backs 0.1 GiB at load.
# A run "passes" when `kv ... elastic ... ceiling=` appears and the first request is served.
set -u
cd "$(dirname "$0")/.."
run() { echo "=== $1  $(date +%H:%M:%S)"
  timeout 700 ./bench.py --label "$1" --flags "--kv int8 --prefill 8192 $2" --scen c1_short 2>&1 | tail -4
  pkill -f serve.server 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 4; }

# 1. the baseline that failed: 8 slots x 131072, everything else as the default
run long8_131072 "--max-context 131072 --max-running 8 --checkpoint-pool-mib 1024"
# 2. no draft rings: DFlash2 keeps one per slot
run long8_131072_spec0 "--max-context 131072 --max-running 8 --checkpoint-pool-mib 1024 --spec 0"
# 3. no checkpoint pool at all (and with it, no checkpoint device buffer)
run long8_131072_cp0 "--max-context 131072 --max-running 8 --prefill 8192"
# 4. half the slots, same context: is it the slot count or the context?
run long4_131072 "--max-context 131072 --max-running 4 --checkpoint-pool-mib 1024"
# 5. the same at 8 slots but 96K: where between 64K and 128K does it break?
run long8_98304 "--max-context 98304 --max-running 8 --checkpoint-pool-mib 1024"
