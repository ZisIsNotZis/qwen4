#!/usr/bin/env bash
# runs19: free VRAM for the expert cache by pinning the KV pool to what 8x32K actually needs.
# The engine clamps kv-capacity to max_concurrency*max_context, so max-context must drop too.
set -uo pipefail
cd /home/z/qwen4/ninfer-all
BASE="--max-context 32768 --max-concurrency 8 --kv-capacity 262144 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 2048 \
--fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"
M=/home/z/ninfer-all/models
MODEL=$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer timeout 900 ./bench.py --label P1_iq1 \
  --flags "$BASE" --scen c1_32k,c8_32k
MODEL=$M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer timeout 900 ./bench.py --label P1_iq3 \
  --flags "$BASE" --scen c1_32k,c8_32k
MODEL=$M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer timeout 900 ./bench.py --label P1_iq4 \
  --flags "${BASE/--host-cache-mib 2048/--host-cache-mib 512} --ngram-io direct" --scen c1_32k,c8_32k
echo "== done"
