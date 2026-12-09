#!/usr/bin/env bash
# host 驻留的两档复测：每个场景再取一次，配合已有样本看离散。
set -u
cd "$(dirname "$0")/.."
FH="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 --kv-resident auto --prefill-chunk 4096 --expert-residency host --host-cache-mib 512 --fast-prefill-kernel --spec mtp --draft-tokens 2"
run(){ echo "=== $1"; timeout 700 ./bench.py --label "$1" --flags "$2" --scen "$3" 2>&1 | grep -E "c1_short|copy1|c8_short|c8_32k|c8_64k|c1_32k"; }
run conf_iq1_1 "$FH --ngram-io buffered" "c1_short,copy1,c8_short"
run conf_iq1_2 "$FH --ngram-io buffered" "c8_32k"
GSQ=/home/z/ninfer-all/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
MODEL=$GSQ run conf_gsq "$FH --ngram-io direct" "c1_short,c8_short,c8_32k,c8_64k_x"
