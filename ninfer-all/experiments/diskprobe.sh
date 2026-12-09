#!/usr/bin/env bash
# diskprobe: is the 17 GiB tier's loss actually SSD reads? run one 32K prefill, sample diskstats.
set -uo pipefail
cd /home/z/qwen4/ninfer-all
MODEL=${MODEL:-/home/z/ninfer-all/models/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer}
EXTRA=${EXTRA:-}
LABEL=${LABEL:-probe}
DEV=$(lsblk -no NAME,MOUNTPOINT | awk '$2=="/home"||$2=="/"{print $1; exit}')
[ -z "${DEV:-}" ] && DEV=$(rootdev=; df -P /home/z | tail -1 | awk '{print $1}' | sed 's#/dev/##;s#[0-9]*$##')
read_disk() { awk -v d="$DEV" '$3==d {s+=$6} END {print s+0}' /proc/diskstats; }
pkill -x ninfer-serve 2>/dev/null; sleep 2
/home/z/ninfer-all/build/apps/ninfer-serve "$MODEL" \
  --ngram-table /home/z/ninfer-all/models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer \
  --port 8080 --max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 \
  --kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 2048 \
  --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp $EXTRA \
  > logs/$LABEL.log 2>&1 &
for i in $(seq 120); do curl -s -m 1 --noproxy '*' localhost:8080/health | grep -q ok && break; sleep 1; done
cat "$MODEL" > /dev/null
a=$(read_disk); t0=$(date +%s%N)
./bench.py --no-server --label ${LABEL}_32k --scen c1_32k
t1=$(date +%s%N); b=$(read_disk)
echo "disk $DEV: $(( (b-a)/1048576 )) MiB read over $(( (t1-t0)/1000000000 )) s"
pkill -x ninfer-serve
