#!/usr/bin/env bash
# Basalt serve for Qwen4-35B-A3B-NVFP4.basalt on RTX 5080 Laptop 16 GB / WSL2.
# Measurements and the reason for each value: FINDINGS.md.
#
#   ./start.sh                          # 8 slots x 64K, int8 KV, drafting on (DFlash2 is the default)
#   LANES=4 CTX=32768 ./start.sh
#   KV=fp16 ./start.sh                  # KV format
#   PLE=ram ./start.sh                  # n-gram table locked in RAM instead of read from the SSD
#   SPEC=0 ./start.sh                   # drafting off   (SPEC=4 -> --spec 4)
#   DRAFTER=mtp ./start.sh              # the MTP block instead of DFlash2
#   EXTRA="--prefill-cpu-share 0" ./start.sh
set -euo pipefail
BASALT=${BASALT:-/home/z/basalt}
PACK=${PACK:-$HOME/.cache/huggingface/hub/models--jesdga--Qwen4-35B-A3B-Basalt/snapshots/8d5b27684bcfd9c4950f443ac727a8802716aa4d/Qwen4-35B-A3B-NVFP4.basalt}
PY=${PY:-/home/z/.venv/bin/python}
PORT=${PORT:-8080}
LANES=${LANES:-8}
CTX=${CTX:-65536}                       # 8x64K measured to fit (KV pool 6.7 GiB, elastic) with PREFILL=8192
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
                                        # what a turn-by-turn continuation needs. 4096 makes the 8x64K
                                        # start fail on VRAM (FINDINGS.md §5); the engine's own default
                                        # silently falls back to "no pool" under RAM pressure, which
                                        # costs multi-turn reuse its checkpoints.
CONV=${CONV:-0}                         # parked conversations in RAM, MiB (0 = off): net-zero on a 2-turn
                                        # workload here, RAM-bound above ~5 sessions (FINDINGS.md §4)
VISION=${VISION:-dynamic}               # off for a deliberately text-only service
EXTRA=${EXTRA:-}

set -- --kv "$KV" --max-context "$CTX" --ple-io "$PLE" --prefill "$PREFILL" \
	--vram-reserve-mib "$VRAM_RESERVE" --ram-reserve-mib "$RAM_RESERVE" \
	--checkpoint-pool-mib "$CPOOL" --conversation-cache-mib "$CONV"
if [ "$SPEC" != "0" ]; then
	set -- "$@" --spec "$SPEC" --drafter "$DRAFTER"
else
	set -- "$@" --spec 0
fi
# shellcheck disable=SC2086
exec "$BASALT/bin/basalt" serve "$PACK" --python "$PY" --port "$PORT" \
	--max-running "$LANES" --vision "$VISION" $EXTRA "$@"
