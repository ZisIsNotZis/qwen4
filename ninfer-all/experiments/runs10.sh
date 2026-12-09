#!/bin/bash
# Does the champion config (8 lanes, 524288-token pool) also serve one 128K request,
# or does that reproduce the old hang at ~120K tokens?
cd "$(dirname "$0")/.." || exit 1
export MODEL=/home/z/ninfer-all/models/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer
B="--max-context 131072 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 --kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 2048 --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"
timeout 900 ./bench.py --label L128pool --flags "$B" --scen c1_128k
echo "exit=$?"
echo ALL_DONE
