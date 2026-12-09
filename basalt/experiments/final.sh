#!/usr/bin/env bash
# Basalt: the canonical numbers for the shipped config, one start per scenario family so that no
# row inherits another row's prefix cache (long64[] has only three distinct prompts, so c4_64k and
# c8_64k would otherwise re-read one of them).
# Writes the labels quoted in FINDINGS.md §3-§4.  Flags: the winner of limits.sh + kvfmt.sh.
set -u
cd "$(dirname "$0")/.."
F="--kv ${KV:-int8} --max-context 65536 --max-running 8 --prefill ${PREFILL:-8192} --checkpoint-pool-mib ${CPOOL:-1024}"
S=${SUFFIX:-}
run() { echo "=== $1  $(date +%H:%M:%S)"
  timeout 900 ./bench.py --label "$1" --flags "$F" --scen "$2" 2>&1 | tail -8
  pkill -f serve.server 2>/dev/null; pkill -x basalt 2>/dev/null; sleep 4; }
run "fin64k$S"  "c8_64k_x"
run "fin128k$S" "c1_64k,c1_128k"
run "fincnv$S"  "conv4t,resume,extend"
run "finsht$S"  "copy1,c1_short,c8_short,c16_short,c1_32k,c8_32k"
