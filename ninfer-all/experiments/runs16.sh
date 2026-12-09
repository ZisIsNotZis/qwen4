#!/usr/bin/env bash
# runs16: host-cache budget sweep on the two ends (does the champion also want 512?)
set -uo pipefail
cd /home/z/qwen4/ninfer-all
BASE="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --fast-prefill-kernel \
--spec mtp --draft-tokens 2 --adaptive-mtp"
M=/home/z/ninfer-all/models
IQ1=$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer
IQ4=$M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer
MODEL=$IQ1 timeout 900 ./bench.py --label IQ1S_hc512 \
  --flags "$BASE --host-cache-mib 512" --scen c1_short,c1_32k,c8_short
MODEL=$IQ1 timeout 900 ./bench.py --label IQ1S_hc1024 \
  --flags "$BASE --host-cache-mib 1024" --scen c1_short,c1_32k,c8_short
MODEL=$IQ4 timeout 900 ./bench.py --label IQ4XS_direct_hc256 \
  --flags "$BASE --host-cache-mib 256 --ngram-io direct" --scen c1_short,c1_32k,c8_short
echo "== done"
