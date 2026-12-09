#!/usr/bin/env bash
# runs27: the code-copy workload (a Coding-Agent staple) on the two artifacts that matter,
# and the context lookup that the engine docs say is built for exactly this case
# (NInfer cli.md: the 8-token lookup copied text 1.86x faster than MTP alone).
# No evict: the artifact is already the hottest thing in the page cache from runs25/26.
set -uo pipefail
cd /home/z/qwen4/ninfer-all
M=/home/z/ninfer-all/models
GSQ=$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
IQ1=$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer
BASE="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --fast-prefill-kernel \
--host-cache-mib 512 --ngram-io direct"
MTP="--spec mtp --draft-tokens 2 --adaptive-mtp"

MODEL=$IQ1 timeout 1200 ./bench.py --label CP_iq1_mtp \
	--flags "$BASE $MTP" --scen copy1,c1_short
MODEL=$GSQ timeout 1200 ./bench.py --label CP_gsq_mtp \
	--flags "$BASE $MTP" --scen copy1,c1_short
MODEL=$GSQ timeout 1200 ./bench.py --label CP_gsq_lookup \
	--flags "$BASE $MTP --lookup-ngram 8 --lookup-draft-tokens 7" --scen copy1,c1_short
echo "== done"
