#!/usr/bin/env bash
# Corrective measurements: re-take the numbers that had no cold evidence
# (capacity at 8x64K, the 16-lane aggregate, and the 17 GiB tier's best point).
# Conclusions and numbers live in REPORT.md only.
set -uo pipefail
cd /home/z/qwen4/ninfer-all

CHAMP="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 \
--kv-dtype rk8v4 --kv-resident 8192 --prefill-chunk 2048 --expert-residency disk \
--host-cache-mib 2048 --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"

# The model download competes for page cache; freeze it while benchmarking.
DL=$(pgrep -f "hf do[w]nload WaveCut" | head -1 || true)
[ -n "${DL:-}" ] && kill -STOP "$DL" && echo "paused download pid=$DL"

echo "== 1/3 cold 8x64K, 8 distinct prompts (no repeats, no shared prefix)"
./bench.py --label C8_64k_cold --flags "$CHAMP" --scen c8_64k_x

echo "== 2/3 16 short lanes, drafting off"
./bench.py --label C16_short_nospec --flags "--max-context 32768 --max-concurrency 16 \
--kv-capacity 524288 --kv-dtype rk8v4 --kv-resident 8192 --prefill-chunk 2048 \
--expert-residency disk --host-cache-mib 2048 --fast-prefill-kernel" --scen c16_short

echo "== 3/3 IQ3_XXS under the champion flags (cross-tier comparison at equal config)"
MODEL=/home/z/ninfer-all/models/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer \
  ./bench.py --label IQ3XXS_champ --flags "$CHAMP" --scen c1_short,c8_short,c1_32k,c8_32k

[ -n "${DL:-}" ] && kill -CONT "$DL" && echo "resumed download pid=$DL"
echo "== done"
