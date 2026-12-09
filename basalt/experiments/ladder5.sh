#!/usr/bin/env bash
# Basalt ladder, step 5.  What step 3/4 settled: 8x32K and 2x64K do not start on this card in
# any shape tried (weights 13.2-14.3 GiB in VRAM, KV pool wants 1.7-3.8 GiB, the pinned host
# fallback fails above ~6.4 GiB of RAM experts).  Open questions left: does ONE 64K session work,
# and does a 5 GiB RAM-expert cap let 8x32K start?
set -u
cd "$(dirname "$0")/.."
# a) one slot at 64K, drafter on: 13.2 GiB weights + ~0.7 GiB KV
./bench.py --label bs_1x64k --flags "--kv int8 --max-context 65536 --max-running 1" \
  --scen c1_64k
# b) 8 x 32K with the RAM experts capped at 5 GiB (the pinned allocation is what fails first)
./bench.py --label bs_8x32k_rb5 --flags "--kv int8 --max-context 32768 --max-running 8 --expert-cache 4600 --resident-budget-gib 5 --vram-reserve-mib 320" \
  --scen c8_short,c8_32k
# c) the agent mix with session affinity: turn 2 of each conversation must be a small read
./bench.py --label bs_agent4x32k_s --flags "--kv int8 --max-context 32768 --max-running 4" \
  --scen conv4a_s,conv4b_s
echo "== done"
