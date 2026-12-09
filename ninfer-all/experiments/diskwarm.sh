#!/usr/bin/env bash
# diskwarm: for one tier, run c1_32k twice with a warm cache and count REAL disk reads
# (sectors_read * 512). Second run is the steady-state number.
set -uo pipefail
cd /home/z/qwen4/ninfer-all
M=/home/z/ninfer-all/models
TBL=$M/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
LABEL=$1; MODEL=$2; shift 2
EXTRA="$*"
ALL="$M/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer $M/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer $TBL"
DEV=$(df -P /home/z | tail -1 | awk '{print $1}' | sed 's#/dev/##;s#p\?[0-9]*$##')
rd() { awk -v d="$DEV" '$3==d {print $6}' /proc/diskstats; }

python3 experiments/evict.py $ALL
cat "$MODEL" >/dev/null; cat "$TBL" >/dev/null
pkill -x ninfer-serve; sleep 2
/home/z/ninfer-all/build/apps/ninfer-serve "$MODEL" --ngram-table "$TBL" --port 8080 \
  --max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
  --kv-resident 8192 --prefill-chunk 2048 --expert-residency disk \
  --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp $EXTRA \
  > logs/${LABEL}.log 2>&1 &
for i in $(seq 180); do curl -s -m 1 --noproxy '*' localhost:8080/health | grep -q ok && break; sleep 1; done
for pass in 1 2; do
	a=$(rd); t0=$(date +%s)
	./bench.py --no-server --label ${LABEL}_p${pass} --scen c1_32k 2>&1 | grep c1_32k
	b=$(rd); t1=$(date +%s)
	echo "  [$LABEL pass$pass] $DEV read $(( (b-a)/2048 )) MiB in $(( t1-t0 )) s"
done
pkill -x ninfer-serve
