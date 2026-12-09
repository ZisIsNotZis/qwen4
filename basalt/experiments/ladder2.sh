#!/usr/bin/env bash
# Basalt ladder, step 2: how many slots and how much context fit on a 16 GB card.
# Step 1 showed 1 slot x 32K works (weights 19.6 GiB = 13.2 GiB VRAM + 6.4 GiB RAM) and that
# 8 slots needs a 3.8 GiB (32K) or 6.7 GiB (64K) KV pool in VRAM -- 13.2 + 3.8 leaves nothing,
# so the start dies on OOM.  Each row below buys that VRAM back a different way.
set -u
cd "$(dirname "$0")/.."
base="--kv int8"

# a) 8 slots x 8K: the short-concurrency case, KV 0.5 GiB
./bench.py --label bs_8x8k        --flags "$base --max-context 8192 --max-running 8" \
  --scen c8_short
# b) 4 slots x 32K: KV 1.9 GiB
./bench.py --label bs_4x32k       --flags "$base --max-context 32768 --max-running 4" \
  --scen c4_32k,c8_short
# c) 8 slots x 32K with 4-bit KV: KV 1.9 GiB instead of 3.8
./bench.py --label bs_8x32k_nvfp4 --flags "--kv nvfp4 --max-context 32768 --max-running 8" \
  --scen c8_short,c8_32k
# d) 8 slots x 32K keeping only 20480 KV cells in VRAM and the rest in pinned RAM
./bench.py --label bs_8x32k_res   --flags "$base --kv-resident 20480 --max-context 32768 --max-running 8" \
  --scen c8_short,c8_32k
# e) 2 slots x 64K: KV 2.7 GiB
./bench.py --label bs_2x64k       --flags "$base --max-context 65536 --max-running 2" \
  --scen c1_64k,c2_32k
echo "== done"
