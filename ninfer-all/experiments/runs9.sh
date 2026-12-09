#!/bin/bash
# Can one stream hold 128K on 16 GB? (earlier attempt hung with mc=8 + 524288 pool:
# prefill spun past ~120K tokens at 400% CPU / 3% GPU for 75 min, killed.)
# Here: one lane, pool == one 128K conversation, expert cache gets everything else.
cd "$(dirname "$0")/.." || exit 1
export MODEL=/home/z/ninfer-all/models/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer
B="--max-context 131072 --max-concurrency 1 --kv-capacity 131072 --kv-dtype rk8v4 --kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 2048 --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"
timeout 1800 ./bench.py --label L128 --flags "$B" --scen c1_128k
echo "exit=$?"
echo ALL_DONE
