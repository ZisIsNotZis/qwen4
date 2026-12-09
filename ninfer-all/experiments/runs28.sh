#!/usr/bin/env bash
# runs28: the GSQ IQ3_S tier at the full 8 x 64K capacity -- the one row REPORT.md §6.1 leaves
# unmeasured.  Cold protocol: evict every other artifact, warm only this one, then run the
# eight-distinct-64K-prompts scenario (c8_64k_x), which is the only scenario where no prompt
# repeats and the pool is exactly full (524288 tokens).
set -uo pipefail
cd /home/z/qwen4/ninfer-all
M=/home/z/ninfer-all/models
TBL=$M/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
IQ1=$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer
GSQ=$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
ALL="$IQ1 $GSQ $TBL $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer"
BASE="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
--kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --fast-prefill-kernel \
--host-cache-mib 512 --ngram-io direct --spec mtp --draft-tokens 2 --adaptive-mtp"
python3 experiments/evict.py $ALL
cat "$GSQ" >/dev/null
MODEL=$GSQ timeout 3600 ./bench.py --label GSQ_c8_64k_x --flags "$BASE" --scen c8_64k_x
echo "== done"
