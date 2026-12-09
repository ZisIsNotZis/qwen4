#!/usr/bin/env bash
# runs23: head-to-head host-cache budget on the champion, same evict+warm protocol.
set -uo pipefail
cd /home/z/qwen4/ninfer-all
M=/home/z/ninfer-all/models
TBL=$M/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
IQ1=$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer
ALL="$IQ1 $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer $TBL"
BASE="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --fast-prefill-kernel \
--spec mtp --draft-tokens 2 --adaptive-mtp"
for hc in 512 1024 2048; do
	python3 experiments/evict.py $ALL
	cat "$IQ1" >/dev/null; cat "$TBL" >/dev/null
	MODEL=$IQ1 timeout 900 ./bench.py --label H_$hc --flags "$BASE --host-cache-mib $hc" \
		--scen c1_short,c1_32k,c8_short
done
echo "== done"
