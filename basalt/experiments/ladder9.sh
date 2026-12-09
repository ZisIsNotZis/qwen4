#!/usr/bin/env bash
# Basalt ladder, step 9: 8 x 64K with the plain defaults + --prefill 8192.  Step 8 showed the
# staging buffer was the only blocker for 8x32K (26.96 s, 3x faster than NInfer IQ1_S's 81.2 s)
# and that 2x64K starts too, so the last question is whether the full 8x64K pool fits.
set -u
cd "$(dirname "$0")/.."
./bench.py --label bs_8x64k_def --flags "--kv int8 --ple-io direct --prefill 8192 --max-context 65536 --max-running 8" \
  --scen c8_64k_x
echo "== done"
