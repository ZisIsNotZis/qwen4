#!/usr/bin/env bash
# Basalt ladder, step 7: the one workload question left.  Step 5/6 showed that a second turn
# which sends prompt+new_text re-reads all 32K even with x-session-id -- but that is not what an
# agent client sends: it echoes the assistant reply too.  conv4t does exactly that
# (turn2 = prompt + "Assistant: " + the turn's own reply + the new observation, same session id).
set -u
cd "$(dirname "$0")/.."
./bench.py --label bs_conv4t --flags "--kv int8 --max-context 36864 --max-running 4" \
  --scen conv4t
echo "== done"
