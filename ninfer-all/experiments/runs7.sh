#!/bin/bash
# IQ3_S (GSQ) — the quality end of the frontier.
cd "$(dirname "$0")/.." || exit 1
export MODEL=/home/z/ninfer-all/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
[ -f "$MODEL" ] || { echo "artifact missing: $MODEL (download still in progress)"; exit 1; }
B="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 --kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 2048 --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"
./bench.py --label Q3S --flags "$B" --scen c1_short,c8_short,c1_32k,c8_32k
echo ALL_DONE
