#!/bin/bash
# IQ1_S decode/prefill levers, same protocol, sequential.
cd /home/z/qwen4/ninfer-all
B="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 --expert-residency disk --host-cache-mib 512 --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp --ngram-io mmap"
S="c1_short,c1_32k,c8_32k"
./s.py --label X0_base   --model IQ1_S --scen $S --flags "$B --kv-resident 8192 --prefill-chunk 2048" 2>&1 | grep -v "^           stats"
./s.py --label X1_kvres32 --model IQ1_S --scen $S --flags "$B --kv-resident 32768 --prefill-chunk 2048" 2>&1 | grep -v "^           stats"
./s.py --label X2_gdn16   --model IQ1_S --scen $S --flags "$B --kv-resident 8192 --prefill-chunk 2048 --gdn-state-fp16 --expert-cache-mib 8192" 2>&1 | grep -v "^           stats"
./s.py --label X3_chunk4096 --model IQ1_S --scen $S --flags "$B --kv-resident 8192 --prefill-chunk 4096" 2>&1 | grep -v "^           stats"
./s.py --label X4_cache8192 --model IQ1_S --scen $S --flags "$B --kv-resident 8192 --prefill-chunk 2048 --expert-cache-mib 8192" 2>&1 | grep -v "^           stats"
