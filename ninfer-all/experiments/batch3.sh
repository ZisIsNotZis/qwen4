#!/bin/bash
cd /home/z/qwen4/ninfer-all
C="--max-context 65536 --max-concurrency 8 --kv-dtype rk8v4 --kv-resident 8192 --expert-residency disk --host-cache-mib 512 --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"
./s.py --label R0_iq3_direct --model IQ3_XXS --scen c1_short,c1_32k,c8_32k --flags "$C --ngram-io direct --kv-capacity 262144 --prefill-chunk 2048" 2>&1 | grep -v "^           stats"
./s.py --label R1_iq3_cpu --model IQ3_XXS --scen c1_short,c1_32k --flags "$C --ngram-io mmap --kv-capacity 262144 --prefill-chunk 2048 --expert-dma-share 0.5" 2>&1 | grep -v "^           stats"
./s.py --label R3_iq3_chunk4096 --model IQ3_XXS --scen c1_short,c1_32k,c8_32k --flags "$C --ngram-io mmap --kv-capacity 262144 --prefill-chunk 4096" 2>&1 | grep -v "^           stats"
./s.py --label R2_iq3_direct_pool128 --model IQ3_XXS --scen c1_short,c1_32k --flags "$C --ngram-io direct --kv-capacity 131072 --prefill-chunk 2048" 2>&1 | grep -v "^           stats"
