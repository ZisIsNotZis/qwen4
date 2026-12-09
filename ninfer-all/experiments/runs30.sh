#!/usr/bin/env bash
# NInfer: draft count on this artifact.  --adaptive-mtp verifies 3..--draft-tokens per round, so
# the shipped "ADAPTIVE=1 DRAFT=2" cannot adapt at all (3..2); fixed 7 was 30% slower than 2 in
# runs29.  This run gives the paired control (2) and the real adaptive range (3..15).
# Single variable: the spec flags.  REPORT.md §6.2.
set -u
cd "$(dirname "$0")/.."
F="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 --kv-resident 8192
   --prefill-chunk 2048 --expert-residency disk --host-cache-mib 512 --ngram-io buffered
   --fast-prefill-kernel --spec mtp"
run() { echo "=== $1  $(date +%H:%M:%S)"
  timeout 900 ./bench.py --label "$1" --flags "$F $2" --scen c1_short,copy1,c1_32k 2>&1 | tail -5
  pkill -x ninfer-serve 2>/dev/null; sleep 4; }
run mtp_ad2   "--draft-tokens 2 --adaptive-mtp"
run mtp_ad15  "--draft-tokens 15 --adaptive-mtp"
run mtp_fix2  "--draft-tokens 2"
