#!/usr/bin/env bash
# runs20: clean tier comparison. Evict every artifact's page cache first, then warm only
# the tier under test, so leftovers from the previous artifact cannot skew it.
set -uo pipefail
cd /home/z/qwen4/ninfer-all
M=/home/z/ninfer-all/models
TBL=$M/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
BASE="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --fast-prefill-kernel \
--spec mtp --draft-tokens 2 --adaptive-mtp"
ALL="$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer $TBL"

run() {  # label artifact flags
	python3 experiments/evict.py $ALL
	cat "$2" > /dev/null; cat "$TBL" > /dev/null
	MODEL=$2 timeout 1200 ./bench.py --label "$1" --flags "$3" --scen c1_short,c1_32k,c8_short,c8_32k
}

run T_iq1 $M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer "$BASE --host-cache-mib 2048"
run T_iq3 $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer "$BASE --host-cache-mib 2048"
run T_iq4 $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer "$BASE --host-cache-mib 512 --ngram-io direct"
echo "== done"
