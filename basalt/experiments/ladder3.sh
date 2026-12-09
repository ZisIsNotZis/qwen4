#!/usr/bin/env bash
# Basalt ladder, step 3: the rows the OOMs in step 2 left open, plus the real agent mix at the
# largest configuration that fits (4 x 32K).  No polling: one run, written as it goes.
set -u
cd "$(dirname "$0")/.."
# a) 8 x 32K, expert cache pinned lower so the KV pool has room (planner overshoots by ~0.3 GiB)
./bench.py --label bs_8x32k_ec --flags "--kv int8 --max-context 32768 --max-running 8 --expert-cache 4200 --vram-reserve-mib 320" \
  --scen c8_short,c8_32k
# b) 2 x 64K
./bench.py --label bs_2x64k --flags "--kv int8 --max-context 65536 --max-running 2" \
  --scen c1_64k,c2_32k
# c) the agent mix at 4 x 32K: four sessions, then continue them; a resume; a shared 30K prefix
./bench.py --label bs_agent4x32k --flags "--kv int8 --max-context 32768 --max-running 4" \
  --scen conv4a,conv4b,resume,shared4,copy1
echo "== done"
