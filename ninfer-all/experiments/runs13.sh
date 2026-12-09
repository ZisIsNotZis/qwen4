#!/usr/bin/env bash
# runs13: wait for the GSQ IQ3_S download to finish, then measure it under the champion flags.
set -uo pipefail
cd /home/z/qwen4/ninfer-all

SNAP=$(ls -d ~/.cache/huggingface/hub/models--WaveCut--Qwen4-35B-A3B-GSQ-RCO-IQ3_S-NInfer-v3/snapshots/*/ | head -1)
ART=$SNAP/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer

for i in $(seq 1 480); do
	pgrep -f 'hf download WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_S' >/dev/null || break
	sleep 15
done
echo "download done at $(date +%H:%M:%S)"
if [ ! -f "$ART" ]; then echo "MISSING $ART"; ls -l "$SNAP"; exit 1; fi
ls -lL "$ART"

CHAMP="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 2048 \
--fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"

MODEL="$ART" timeout 900 ./bench.py --label IQ3S_champ --flags "$CHAMP" \
	--scen c1_short,c8_short,c1_32k,c8_32k,c8_64k_x
echo "== done"
