#!/usr/bin/env bash
# 四个 NInfer 档在同一套出货配置下的完整测量（st 表按工件自动选）。
set -u
cd "$(dirname "$0")/.."
F="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 --kv-resident auto --prefill-chunk 4096 --host-cache-mib 512 --ngram-io direct --fast-prefill-kernel --spec mtp --draft-tokens 2"
run(){ echo "=== $1"; timeout 1200 ./bench.py --label "$1" --flags "$F --expert-residency $2" --scen c8_64k_x,c1_short,c1_32k,c8_32k 2>&1 | grep -E "c8_64k_x|c1_short|c1_32k|c8_32k"; }
MODEL=/home/z/ninfer-all/models/Qwen4-35B-A3B-UD-IQ3_XXS-dflash2-ninfer-v3.ninfer run tier_iq3xxs disk
MODEL=/home/z/ninfer-all/models/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer run tier_iq4xs disk
