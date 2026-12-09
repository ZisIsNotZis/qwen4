#!/usr/bin/env bash
# runs21: hypothesis — the tier gap is DOMINATED by host-side footprint, not by artifact size.
# pinned host memory (host KV + checkpoint images) competes with the artifact's page cache.
# Shrink both the pool (max-context 32K) and the pinned checkpoint budget, and (for big
# artifacts) take the n-gram table out of the page cache with --ngram-io direct.
set -uo pipefail
cd /home/z/qwen4/ninfer-all
M=/home/z/ninfer-all/models
TBL=$M/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
ALL="$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer $TBL"
SMALL="--max-context 32768 --max-concurrency 8 --kv-capacity 262144 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 512 \
--fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"
run() {
	python3 experiments/evict.py $ALL
	cat "$2" >/dev/null; cat "$TBL" >/dev/null
	MODEL=$2 timeout 1200 ./bench.py --label "$1" --flags "$3" --scen c1_32k,c2_32k,c8_32k
}
run R_iq1 $M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer "$SMALL"
run R_iq3 $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer "$SMALL --ngram-io direct"
run R_iq4 $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer "$SMALL --ngram-io direct"
echo "== done"
