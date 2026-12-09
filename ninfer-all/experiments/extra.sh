#!/usr/bin/env bash
# 补三格：NInfer 两档的单流 64K/128K（host 驻留）、llama.cpp 的 64K/8×64K。
set -u
cd "$(dirname "$0")/.."
F="--max-concurrency 8 --kv-dtype rk8v4 --kv-resident auto --prefill-chunk 4096 --expert-residency host --host-cache-mib 512 --fast-prefill-kernel --spec mtp --draft-tokens 2"
echo "=== IQ1_S 1 lane 128K + 64K"
timeout 700 ./bench.py --label x_iq1_128k --flags "$F --max-context 131072 --max-concurrency 1 --kv-capacity 131072 --ngram-io buffered" --scen c1_128k,c1_64k 2>&1 | grep -E "c1_128k|c1_64k"
pkill -x ninfer-serve; sleep 4
echo "=== GSQ IQ3_S 1 lane 128K"
MODEL=/home/z/ninfer-all/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer timeout 800 ./bench.py --label x_gsq_128k --flags "$F --max-context 131072 --max-concurrency 1 --kv-capacity 131072 --ngram-io direct" --scen c1_128k,c1_64k 2>&1 | grep -E "c1_128k|c1_64k"
pkill -x ninfer-serve; sleep 4
