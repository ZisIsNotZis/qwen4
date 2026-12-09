#!/usr/bin/env bash
# runs14: the 17/20 GiB tiers with the n-gram table taken OUT of the page cache.
# Rationale: artifact + IQ4_NL table exceeds 27 GB, so the table evicts the experts.
# --ngram-io direct reads rows past the page cache, leaving RAM for the artifact.
set -uo pipefail
cd /home/z/qwen4/ninfer-all

BASE="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 2048 \
--fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"

M=/home/z/ninfer-all/models
IQ3=$M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer
IQ4=$M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer

MODEL=$IQ3 timeout 900 ./bench.py --label IQ3XXS_direct \
	--flags "$BASE --ngram-io direct" --scen c1_short,c1_32k,c8_short
MODEL=$IQ4 timeout 900 ./bench.py --label IQ4XS_direct \
	--flags "$BASE --ngram-io direct" --scen c1_short,c1_32k,c8_short
echo "== done"
