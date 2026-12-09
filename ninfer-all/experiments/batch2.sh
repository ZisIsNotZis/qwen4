#!/bin/bash
cd /home/z/qwen4/ninfer-all
C="--max-context 65536 --max-concurrency 8 --kv-dtype rk8v4 --kv-resident 8192 --expert-residency disk --host-cache-mib 512 --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp --ngram-io mmap"
S="c1_short,c1_32k,c8_32k"
./s.py --label Y0_cublas4k --model IQ1_S --scen $S --flags "$C --kv-capacity 524288 --prefill-chunk 4096 --prefill-cublas" 2>&1 | grep -v "^           stats"
./s.py --label Y1_cublas8k --model IQ1_S --scen c1_32k,c8_32k --flags "$C --kv-capacity 524288 --prefill-chunk 8192 --prefill-cublas" 2>&1 | grep -v "^           stats"
./s.py --label Q0_iq3_mmap --model IQ3_XXS --scen $S --flags "$C --kv-capacity 262144 --prefill-chunk 2048" 2>&1 | grep -v "^           stats"
./s.py --label Q1_iq3_cublas --model IQ3_XXS --scen $S --flags "$C --kv-capacity 262144 --prefill-chunk 4096 --prefill-cublas" 2>&1 | grep -v "^           stats"
