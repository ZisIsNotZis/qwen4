#!/usr/bin/env bash
# Basalt ladder, step 1: does the engine run on this box at all, and what does it cost?
# Every step is one bench.py invocation, so each has its own server start and its own
# page-cache warm-up.  Run from ~/qwen4/basalt.  ~25 min in total.
set -u
cd "$(dirname "$0")/.."
base="--kv int8"

# 1. one slot, 8K context: the honest single-stream number, drafting on (DFlash2 default)
./bench.py --label bs_1slot      --flags "$base --max-context 32768 --max-running 1" \
  --scen c1_short,c1_32k
# 2. the same without drafting: what the drafter is worth here
./bench.py --label bs_1slot_spec0 --flags "$base --max-context 32768 --max-running 1 --spec 0" \
  --scen c1_short
# 3. eight slots: does the KV pool and the expert tier hold 8 x 32K, and at what rate
./bench.py --label bs_8slot_32k  --flags "$base --max-context 32768 --max-running 8" \
  --scen c8_short,c8_32k
# 4. eight slots at 64K: capacity edge
./bench.py --label bs_8slot_64k  --flags "$base --max-context 65536 --max-running 8" \
  --scen c1_64k,c4_64k
# 5. what an agent actually does with the same sessions: continue them, and resume one
./bench.py --label bs_agent       --flags "$base --max-context 65536 --max-running 8" \
  --scen conv8a,conv8b,resume,shared4,copy1
