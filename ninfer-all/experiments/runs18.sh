#!/usr/bin/env bash
# runs18: fair tier comparison at 8x32K: the KV pool only needs LANES*CTX, so give the
# freed VRAM to the expert cache instead of reserving 64K/lane nobody uses.
set -uo pipefail
cd /home/z/qwen4/ninfer-all
BASE="--max-context 65536 --max-concurrency 8 --kv-capacity 262144 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 2048 \
--fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"
M=/home/z/ninfer-all/models
IQ1=$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer
IQ3=$M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer
IQ4=$M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer
MODEL=$IQ1 timeout 900 ./bench.py --label IQ1S_pool256 --flags "$BASE" --scen c1_32k,c8_32k
MODEL=$IQ3 timeout 900 ./bench.py --label IQ3XXS_pool256 --flags "$BASE" --scen c1_32k,c8_32k
MODEL=$IQ4 timeout 900 ./bench.py --label IQ4XS_pool256 --flags "${BASE/--host-cache-mib 2048/--host-cache-mib 512} --ngram-io direct" --scen c1_32k,c8_32k
echo "== done"
