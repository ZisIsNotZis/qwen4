#!/bin/bash
# FAILED EXPERIMENT (kept as evidence, do not re-run): the engine rejects
# --expert-profile for disk-resident experts ("expert routing profiles require host experts"),
# and host residency does not work on WSL2. See ../REPORT.md section 5.
# Does a recorded expert-routing profile beat cold-start LRU at 8x32K?
cd "$(dirname "$0")/.." || exit 1
export MODEL=/home/z/ninfer-all/models/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer
C="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 --kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 2048 --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"
rm -f /tmp/iq1s_profile.json
./bench.py --label P_out  --flags "$C --expert-profile-out /tmp/iq1s_profile.json" --scen c8_32k
./bench.py --label P_used --flags "$C --expert-profile /tmp/iq1s_profile.json"     --scen c8_32k
./bench.py --label P_none --flags "$C"                                             --scen c8_32k
ls -l /tmp/iq1s_profile.json
echo ALL_DONE
