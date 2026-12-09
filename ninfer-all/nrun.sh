#!/usr/bin/env bash
# start ninfer-serve, wait for health, report startup time + VRAM.  args: extra flags
set -uo pipefail
BIN=/home/z/ninfer-all/build/apps/ninfer-serve
MODEL=${MODEL:-/home/z/ninfer-all/models/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer}
NG=${NG:-/home/z/ninfer-all/models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer}
PORT=${PORT:-8080}
LOG=${LOG:-$(dirname "$0")/logs/server.log}
mkdir -p "$(dirname "$LOG")"
pkill -x ninfer-serve 2>/dev/null; sleep 1
: > "$LOG"
t0=$(date +%s.%N)
"$BIN" "$MODEL" --ngram-table "$NG" --port "$PORT" "$@" >>"$LOG" 2>&1 &
for i in $(seq 1 2400); do
  if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then break; fi
  if ! pgrep -x ninfer-serve >/dev/null; then echo "SERVER DIED"; head -3 "$LOG"; exit 1; fi
  sleep 0.25
done
t1=$(date +%s.%N)
curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" || { echo "NO HEALTH"; tail -25 "$LOG"; exit 1; }
echo "startup_seconds=$(echo "$t1-$t0"|bc)"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
grep -iE "expert|kv|cache|concurren|context|warning|error" "$LOG" | tail -25
