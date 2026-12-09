#!/usr/bin/env bash
# NInfer: is --adaptive-mtp equivalent to the best fixed draft count on a copy workload?
# docs/cli.md: adaptive "picks 15 or 7 drafts each round"; 11-15 is up to 1.85x faster than 3 when
# the output reproduces the input, 7 is ~10% faster for new code. Only 1/2/3/4/6 were ever run here.
# Single variable: --draft-tokens / --adaptive-mtp.  Discriminator: copy1 (rename the whole file).
# REPORT.md §6.2.
set -u
cd "$(dirname "$0")/.."
F="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 --kv-resident 8192
   --prefill-chunk 2048 --expert-residency disk --host-cache-mib 512 --ngram-io buffered
   --fast-prefill-kernel --spec mtp --ngram-table /home/z/ninfer-all/models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer"
run() {  # label, extra spec flags
  echo "=== $1  $(date +%H:%M:%S)"
  timeout 900 ./bench.py --label "$1" --flags "$F $2" --scen c1_short,copy1,c1_32k 2>&1 | tail -12
  pkill -x ninfer-serve 2>/dev/null; sleep 4
}
run mtp_ad7  "--adaptive-mtp"
run mtp_fix7 "--draft-tokens 7"
run mtp_fix15 "--draft-tokens 15"
