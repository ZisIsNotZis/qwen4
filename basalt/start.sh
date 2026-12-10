#!/usr/bin/env bash
# Basalt serve for Qwen4-35B-A3B-NVFP4.basalt on RTX 5080 Laptop 16 GB / WSL2.
# Measurements and the reason for each value: FINDINGS.md (limits: §5.8).
#
#   ./start.sh                          # 8 slots x 64K, int8 KV, drafting on (DFlash2 is the default)
#   LANES=4 CTX=32768 ./start.sh
#   LANES=1 CTX=131072 ./start.sh       # one long agent session (measured: starts, fin128k)
#   LANES=1 CTX=262144 ./start.sh       # the engine allows it (8192..1048576); not measured on this card
#   LANES=16 CTX=8192 ./start.sh        # many short streams
#   KV=fp16 ./start.sh                  # KV format
#   PLE=ram ./start.sh                  # n-gram table locked in RAM instead of read from the SSD
#   SPEC=0 ./start.sh                   # drafting off   (SPEC=4 -> --spec 4)
#   DRAFTER=mtp ./start.sh              # the MTP block instead of DFlash2
#   EXTRA="--prefill-cpu-share 0" ./start.sh
#   HOST=0.0.0.0 API_KEY=... ./start.sh # serve other machines (the server demands a key)
#
# Nothing in this file is an engine limit.  --max-context takes 8192..1048576
# (docs/models/qwen4-35b-a3b.md) and --max-running 1..64 (serve/config.py RUNNING_MAX,
# kernels/verify_kernels.hpp kMaxBatchSlots); the two numbers below are the shape this
# machine was measured at, not a rule.
#
# The one arithmetic worth knowing: int8 K/V costs ~12.6 KiB per position, and the elastic
# pool this card backs holds ~524288 cells (its `kv ... ceiling=` line), so the quantity you
# are choosing is LANES x CTX.  CTX is a per-slot ceiling, not a reservation: each slot is
# backed on demand. Check the reported pool ceiling even for one full-length request.
# The 8 x 131072 run failed during loading (FINDINGS §5.8).
set -euo pipefail
BASALT=${BASALT:-/home/z/basalt}
PACK=${PACK:-$HOME/.cache/huggingface/hub/models--jesdga--Qwen4-35B-A3B-Basalt/snapshots/8d5b27684bcfd9c4950f443ac727a8802716aa4d/Qwen4-35B-A3B-NVFP4.basalt}
PY=${PY:-/home/z/.venv/bin/python}
PORT=${PORT:-8080}
LANES=${LANES:-8}                        # request slots, 1..64 (0 = the engine's own default, one slot)
CTX=${CTX:-65536}                       # per-slot context ceiling; 8x64K is the measured full-load point
KV=${KV:-int8}
PLE=${PLE:-direct}
SPEC=${SPEC:-8}
DRAFTER=${DRAFTER:-dflash2}
PREFILL=${PREFILL:-8192}                  # prompt chunk; the default `auto` asks for a staging buffer
                                        # the size of --max-context, which fails on this box at 64K
VRAM_RESERVE=${VRAM_RESERVE:-400}          # 700 (引擎默认) 会饿死专家缓存：32K 单流 decode 196→242、
                                          # copy1 366→497（FINDINGS §5.6）。200–500 等价
RAM_RESERVE=${RAM_RESERVE:-4096}          # 03718b9 的自动专家缓存按总 RAM 预算算；2048 在 26 GB 机器上
                                          # 会把显存填满，KV 池 map 失败（FINDINGS §5.0）
CPOOL=${CPOOL:-1024}                    # pinned RAM for conversation checkpoints: 2 per slot, which is
                                        # what a turn-by-turn continuation needs (~128 MiB x LANES;
                                        # raise it with LANES). 4096 makes the 8x64K start fail on VRAM
                                        # (FINDINGS.md §5); the engine's own default silently falls back
                                        # to "no pool" under RAM pressure, which costs multi-turn reuse
                                        # its checkpoints.
CONV=${CONV:-0}                         # parked conversations in RAM, MiB (0 = off): net-zero on a 2-turn
                                        # workload here, RAM-bound above ~5 sessions (FINDINGS.md §4)
VISION=${VISION:-dynamic}               # off for a deliberately text-only service
PAYLOAD=${PAYLOAD:-256}                 # MiB a request body may be; the server's default, raised per need
FIT=${FIT:-0}                           # 1 = clamp max_tokens to the room left instead of 400
HOST=${HOST:-127.0.0.1}                 # 0.0.0.0 serves other machines; the server then wants API_KEY
API_KEY=${API_KEY:-}
EXTRA=${EXTRA:-}

# This machine backs ~524288 K/V cells in the elastic pool (its start line's `ceiling=`, MODEL.md §1.1).
# Above LANES x CTX the start may fail at load - 8x131072 did (FINDINGS §5.8) - and even when it starts,
# the slots can no longer all reach CTX at once.  Warn, never refuse: another card has another pool.
CELLS=${CELLS:-524288}
if [ "$LANES" -gt 0 ] && [ "$((LANES * CTX))" -gt "$CELLS" ]; then
	echo "warning: LANES x CTX = $((LANES * CTX)) positions, above the ~$CELLS cells this card backs" >&2
	echo "         (12.6 KiB each). Lower LANES or CTX, or KV=q4_0/nvfp4 for about half a cell." >&2
fi

set -- --kv "$KV" --max-context "$CTX" --ple-io "$PLE" --prefill "$PREFILL" \
	--vram-reserve-mib "$VRAM_RESERVE" --ram-reserve-mib "$RAM_RESERVE" \
	--checkpoint-pool-mib "$CPOOL" --conversation-cache-mib "$CONV"
if [ "$SPEC" != "0" ]; then
	set -- "$@" --spec "$SPEC" --drafter "$DRAFTER"
else
	set -- "$@" --spec 0
fi
SERVER=(--port "$PORT" --vision "$VISION" --host "$HOST" --max-payload-mib "$PAYLOAD")
[ "$LANES" -gt 0 ] && SERVER+=(--max-running "$LANES")
[ "$FIT" = "1" ] && SERVER+=(--fit-max-tokens)
[ -n "$API_KEY" ] && SERVER+=(--api-key "$API_KEY")
# shellcheck disable=SC2086
exec "$BASALT/bin/basalt" serve "$PACK" --python "$PY" "${SERVER[@]}" $EXTRA "$@"
