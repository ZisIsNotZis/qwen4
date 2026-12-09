#!/usr/bin/env bash
# Adaptive Qwen4-35B-A3B inference service (llama-server, RTX 5080 Laptop 16GB / WSL2).
#
#   ./start.sh              # default: 8 concurrent slots x 64K ctx   (fit to real workload)
#   MODE=agent ./start.sh   # 16 concurrent slots x 32K ctx            (many short sessions)
#   PORT=8081 ./start.sh    # different port
#   WATCH=0 ./start.sh      # no auto-restart on crash
#
# Endpoints:  POST /v1/chat/completions, /completion, GET /slots, /metrics, /health
set -euo pipefail

SNAPSHOT="$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c"
DEFAULT_MODEL="$SNAPSHOT/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
MODEL="${MODEL:-$DEFAULT_MODEL}"
if [[ "$MODEL" == "$DEFAULT_MODEL" && -s "$SNAPSHOT/mmproj-BF16.gguf" ]]; then
  MMPROJ="${MMPROJ-$SNAPSHOT/mmproj-BF16.gguf}"
fi
BIN="${BIN:-/home/z/llama.cpp/build/bin/llama-server}"
PORT="${PORT:-8080}"
MODE="${MODE:-long}"       # long = 8x64K (default), agent = 16x32K
WATCH="${WATCH:-1}"
THREADS="${THREADS:-4}"
EXPERT_CACHE_MIB="${EXPERT_CACHE_MIB:-6500}"

[[ -x "$BIN" ]] || { echo "llama-server not found: $BIN" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }

case "$MODE" in
  long)  NSLOTS=8;  CTX=524288;  ECP_MIB="$EXPERT_CACHE_MIB" ;;    # 64K per slot (default)
  agent) NSLOTS=16; CTX=524288;  ECP_MIB=$((EXPERT_CACHE_MIB - 500)) ;; # 32K per slot
  *) echo "MODE must be agent|long" >&2; exit 1 ;;
esac

ARGS=(
  -m "$MODEL"
  -c "$CTX"                # KV pool: $NSLOTS * (CTX/NSLOTS) tokens
  -np "$NSLOTS"            # slots; keeps kv_unified off (unified is ~2x slower for this hybrid model)
  -ctk q4_0 -ctv q4_0      # 9.9 KB/token KV; PPL identical to q8_0 on code text (see FINDINGS.md)
  -ngl 999 -cmoe           # all layers on GPU, MoE experts host-resident + GPU expert cache
  --fit off
  --moe-cache-mib "$ECP_MIB"
  --moe-cache-cpu-share 0.0
  -ub 2048 -b 4096         # big physical batch; see FINDINGS.md
  -t "$THREADS"
  --ctx-checkpoints 4      # in-slot partial-prefix reuse
  --no-context-shift
  --host 0.0.0.0 --port "$PORT"
  --metrics --slots --no-webui
)
if [[ -n "${MMPROJ:-}" ]]; then
  ARGS+=(--mmproj "$MMPROJ")
fi

# optional: retain sessions beyond the $NSLOTS resident slots in host RAM.
# costs ~1s of extra TTFT per burst (slot states are copied out on every new task),
# so it stays off unless you routinely juggle more sessions than slots.
if [[ "${RETENTION:-0}" == "1" ]]; then
  ARGS+=(--cache-ram "${CACHE_RAM_MB:-2048}" --cache-idle-slots)
fi

echo "starting llama-server [$MODE] ${NSLOTS} slots, $((CTX/NSLOTS)) ctx/slot, expert cache ${ECP_MIB} MiB, port $PORT"

if [[ "$WATCH" != "1" ]]; then
  exec "$BIN" "${ARGS[@]}"
fi

# auto-restart loop: a request that overflows the slot context makes llama-server exit
while true; do
  "$BIN" "${ARGS[@]}" || true
  echo "llama-server exited (code $?), restarting in 2s" >&2
  sleep 2
done
