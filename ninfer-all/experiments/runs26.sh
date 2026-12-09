#!/usr/bin/env bash
# runs26: does the DFlash2 drafter that the GSQ artifact carries pay on this box?
# The artifact (unlike the Unsloth ones) has RadixArk's DFlash2 block appended, so
# `--spec dflash2 --draft-tokens N --draft-min-p P` is available. Docs: it wins on code and
# structured output and loses on prose, and with disk experts it keeps every draft.
# Control is GSQ_direct from runs25 (same artifact, same flags, MTP drafting).
set -uo pipefail
cd /home/z/qwen4/ninfer-all
M=/home/z/ninfer-all/models
TBL=$M/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
IQ1=$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer
GSQ=$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
ALL="$IQ1 $GSQ $TBL $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer"
BASE="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --fast-prefill-kernel \
--host-cache-mib 512 --ngram-io direct"

python3 experiments/evict.py $ALL
cat "$GSQ" >/dev/null
MODEL=$GSQ timeout 2400 ./bench.py --label GSQ_df2 \
	--flags "$BASE --spec dflash2 --draft-tokens 4 --draft-min-p 0.7" \
	--scen c1_short,c1_32k,copy1,c8_short
echo "== done"
