#!/usr/bin/env bash
# runs25: the GSQ-RCO IQ3_S artifact (16.98 GiB) on NInfer, same evict+warm protocol as runs20.
# The question this answers: is the middle quality tier (PPL +1.1% vs IQ1_S's +2.2%) usable at
# all on 26 GB of RAM, and what does it cost against the IQ1_S champion?  Same flags, only the
# artifact (and the n-gram I/O mode, which matters at this size: 17 GiB + 10.7 GiB table > RAM).
set -uo pipefail
cd /home/z/qwen4/ninfer-all
M=/home/z/ninfer-all/models
TBL=$M/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
IQ1=$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer
GSQ=$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
ALL="$IQ1 $GSQ $TBL $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer"
BASE="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --fast-prefill-kernel --host-cache-mib 512"

for mode in buffered direct; do
	python3 experiments/evict.py $ALL
	cat "$GSQ" >/dev/null
	[ "$mode" = buffered ] && cat "$TBL" >/dev/null
	MODEL=$GSQ timeout 2400 ./bench.py --label GSQ_${mode} \
		--flags "$BASE --ngram-io $mode --spec mtp --draft-tokens 2 --adaptive-mtp" \
		--scen c1_short,c1_32k,c8_short,c8_32k
done
# same protocol for the champion, so the cross-day comparison is against a re-measured control
python3 experiments/evict.py $ALL
cat "$IQ1" >/dev/null; cat "$TBL" >/dev/null
MODEL=$IQ1 timeout 2400 ./bench.py --label GSQ_ctl_iq1 --flags "$BASE --spec mtp --draft-tokens 2 --adaptive-mtp" \
	--scen c1_short,c1_32k,c8_short,c8_32k
echo "== done"
