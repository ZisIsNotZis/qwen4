#!/usr/bin/env bash
# NInfer canonical numbers for the shipped config (IQ1_S, rk8v4 KV, mtp with 2 drafts).
# --adaptive-mtp is dropped: with --draft-tokens 2 it verifies 3..2, i.e. it cannot adapt
# (runs30: fixed 2 and adaptive-2 are the same within noise, adaptive 3..15 costs 20-30%).
# c8_64k_x runs first: LONG64X8[0] starts with LONG[0], which c1_32k would leave in the prefix cache.
set -u
cd "$(dirname "$0")/.."
F="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 --kv-resident 8192
   --prefill-chunk 2048 --expert-residency disk --host-cache-mib 512 --ngram-io buffered
   --fast-prefill-kernel --spec mtp --draft-tokens 2"
timeout 1500 ./bench.py --label FIN_iq1s --flags "$F" \
  --scen c8_64k_x,c1_short,c8_short,c16_short,c1_32k,c8_32k 2>&1 | tail -8
pkill -x ninfer-serve 2>/dev/null
