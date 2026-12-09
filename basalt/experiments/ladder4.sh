#!/usr/bin/env bash
# Basalt ladder, step 4: close the two failures of step 3 and measure the workload that matters.
#
# Step 3 showed: 8x32K OOMs even with the VRAM expert cache cut to 4200 blobs (the engine then
# puts 10.4 GiB of experts in RAM and the pinned allocation fails), and 2x64K dies in
# "verify: mapped staging allocation failed".  Both smell like the WSL2 pinned-memory ceiling
# that also broke NInfer's `--expert-residency host`, so b) caps the RAM expert budget and a)
# drops the drafter, whose verify pass is what asked for the staging buffer.
set -u
cd "$(dirname "$0")/.."
# a) 64K with the drafter off: separate "64K is impossible" from "the drafter's 64K verify is"
./bench.py --label bs_2x64k_nospec --flags "--kv int8 --max-context 65536 --max-running 2 --spec 0" \
  --scen c1_64k,c2_32k
# b) 8 x 32K with at most 5 GiB of experts in host RAM
./bench.py --label bs_8x32k_rb5 --flags "--kv int8 --max-context 32768 --max-running 8 --expert-cache 4600 --resident-budget-gib 5 --vram-reserve-mib 320" \
  --scen c8_short,c8_32k
# c) the agent mix with session affinity: turn 2 of each conversation must be a small read
./bench.py --label bs_agent4x32k_s --flags "--kv int8 --max-context 32768 --max-running 4" \
  --scen conv4a_s,conv4b_s
echo "== done"
