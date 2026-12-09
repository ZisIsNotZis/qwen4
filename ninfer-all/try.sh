#!/usr/bin/env bash
# try.sh LABEL -- flags...
label=$1; shift
cd "$(dirname "$0")"; echo "RUNNING: $@"
./nrun.sh "$@" >/tmp/nrun.$label.out 2>&1 || { echo "$label STARTFAIL"; tail -3 /tmp/nrun.$label.out; exit 1; }
echo "== $label: $(grep -o 'state [0-9]* MiB, workspace [0-9]* MiB, expert cache [0-9]* MiB' logs/server.log | head -1) vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
python3 quick.py 8080
