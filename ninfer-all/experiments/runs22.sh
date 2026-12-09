#!/usr/bin/env bash
# runs22: the actual workload — 8 distinct 64K sessions per tier, each tier at its own best
# host-side budget (small pinned, table direct for the big artifacts).
set -uo pipefail
cd /home/z/qwen4/ninfer-all
M=/home/z/ninfer-all/models
TBL=$M/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
ALL="$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer $TBL"
BIG="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 512 \
--fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"
run() {
	python3 experiments/evict.py $ALL
	cat "$2" >/dev/null; cat "$TBL" >/dev/null
	MODEL=$2 timeout 1800 ./bench.py --label "$1" --flags "$3" --scen c8_64k_x
}
run K_iq1 $M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer "$BIG"
run K_iq3 $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer "$BIG --ngram-io direct"
run K_iq4 $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer "$BIG --ngram-io direct"
echo "== done"
