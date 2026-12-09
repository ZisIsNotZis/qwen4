#!/bin/bash
# Steady-state 8-lane 32K: conv32a prefills the 8 sessions, conv32b is the warm second turn
# (same 8 prompts + a short follow-up) -> true aggregate decode at 32K, and the session reuse rate.
cd /home/z/qwen4/ninfer-all
C="--max-context 65536 --max-concurrency 8 --kv-dtype rk8v4 --kv-resident 8192 --expert-residency disk --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp --ngram-io mmap --kv-capacity 524288 --prefill-chunk 2048"
./s.py --label Z0_hc512  --model IQ1_S --scen conv32a,conv32b --flags "$C --host-cache-mib 512" 2>&1 | grep -v "^           stats"
./s.py --label Z1_hc1536 --model IQ1_S --scen conv32a,conv32b --flags "$C --host-cache-mib 1536" 2>&1 | grep -v "^           stats"
./s.py --label Z2_kvres16 --model IQ1_S --scen conv32a,conv32b --flags "$C --host-cache-mib 512 --kv-resident 16384" 2>&1 | grep -v "^           stats"
