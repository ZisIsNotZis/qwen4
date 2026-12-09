#!/usr/bin/env bash
# Basalt ladder, step 6.  Two hypotheses from step 5:
#  1. the 64K prompt died on "prefill: host buffers or events for a chunk of 65536 tokens" --
#     a pinned staging buffer sized by the chunk.  `--prefill 8192` should shrink it.
#  2. the second turn of a conversation re-read all 32K even with x-session-id.  The KV pool was
#     exactly 4 x 32K = full, so appending 27 tokens had no cell to grow into.  `--max-context
#     36864` gives each slot 4K of slack.
set -u
cd "$(dirname "$0")/.."
./bench.py --label bs_1x64k_p8k --flags "--kv int8 --max-context 65536 --max-running 1 --prefill 8192" \
  --scen c1_64k
./bench.py --label bs_agent4x36k --flags "--kv int8 --max-context 36864 --max-running 4" \
  --scen conv4a_s,conv4b_s,resume
echo "== done"
