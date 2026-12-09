#!/usr/bin/env bash
# Qwen4-35B-A3B service, RTX 5080 Laptop 16 GB / WSL2.
# REPORT.md is the only place where the measurements behind these flags live.
#
#   ./start.sh                     # 8 lanes x 64K, drafting on
#   LANES=16 CTX=32768 SPEC=none ./start.sh   # 16 lanes x 32K, no drafting
#   LANES=1 CTX=65536 ./start.sh       # one lane, interactive
#   LANES=1 CTX=131072 ./start.sh      # one lane, 128K (pool = 131072)
#   SPEC=none ./start.sh               # no drafting
set -euo pipefail

ROOT=${ROOT:-/home/z/ninfer-all}
BIN=${BIN:-$ROOT/build/apps/ninfer-serve}
MODEL=${MODEL:-$ROOT/models/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer}
TABLE=${TABLE:-}                        # 表按工件选：GSQ-RCO 档必须配 BF16 表（发布方要求），
                                        # Unsloth 档用它自己命名的 IQ4_NL 表
PORT=${PORT:-8080}
LANES=${LANES:-8}
CTX=${CTX:-65536}                       # per-request context ceiling
SPEC=${SPEC:-mtp}                       # mtp | dflash2 | none  (dflash2 needs an artifact carrying the drafter)
DRAFT=${DRAFT:-2}                       # drafts per round. 2 is the measured optimum on this artifact:
                                        # 7 and adaptive(3..15) are both 20-30% slower (REPORT.md §6.2)
ADAPTIVE=${ADAPTIVE:-0}                 # --adaptive-mtp verifies 3..DRAFT per round, so it cannot adapt
                                        # at DRAFT=2; it is a no-op there and is off
RESIDENCY=${RESIDENCY:-auto}            # auto：<=15 GiB 的工件用 host（专家锁在主机内存，单流 decode
                                        # 高 50%+、8x64K 墙钟低 12%）；17 GiB 档用 disk——pinned 专家
                                        # 加 BF16 表的直读缓冲在 26 GB 里装不下（REPORT §6.4）
KV_RESIDENT=${KV_RESIDENT:-auto}         # KV 每层驻留位置数；host 专家下 auto(32768) 与 8192 不可分辨
PREFILL_CHUNK=${PREFILL_CHUNK:-4096}   # 文档给"专家在文件里"的值。2048 慢 14-24%（REPORT §3.4）
KV=${KV:-rk8v4}                         # int8 | rk8v4 | rk4v4 | nvfp4 (bf16 costs ~34% single-stream speed here)
HOST_CACHE=${HOST_CACHE:-512}           # MiB of pinned session images. The trade-off between this,
                                        # the page cache and the n-gram table is measured in REPORT.md.
NGIO=${NGIO:-auto}                      # buffered | direct | auto: direct for artifacts >= ~15 GiB,
                                        # whose 10.7 GiB n-gram table no longer fits beside them in RAM
                                        # (REPORT.md §6.1: 17 GiB tier +37% single-stream with direct)
if [ "$NGIO" = auto ]; then
  if [ "$(stat -Lc %s "$MODEL")" -gt 16000000000 ]; then NGIO=direct; else NGIO=buffered; fi
fi

if [ "$RESIDENCY" = auto ]; then
  if [ "$(stat -Lc %s "$MODEL")" -gt 15000000000 ]; then RESIDENCY=disk; else RESIDENCY=host; fi
fi

if [ -z "$TABLE" ]; then
  case "$MODEL" in
    *GSQ*) TABLE=$ROOT/models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer ;;
    *)     TABLE=$ROOT/models/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer ;;
  esac
fi

CAP=$(( LANES * CTX ))                  # KV pool, tokens; 8x64K = 524288 was the measured maximum
if [ "$CAP" -gt 524288 ]; then
  echo "warning: LANES*CTX=$CAP tokens > 524288 (the largest pool measured on 16 GB)." >&2
  echo "         16 lanes need CTX=32768; a 128K lane needs LANES=1." >&2
fi
# Default to Vision only on the locally verified artifact; other conversions may omit the tower.
VISION=${VISION:-auto}
if [[ "$VISION" == 1 || ( "$VISION" == auto && "$MODEL" == "$ROOT/models/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer" ) ]]; then
  set -- --vision --vision-residency "${VISION_RESIDENCY:-overlay}" \
    --vision-max-merged "${VISION_MAX_MERGED:-1024}" "$@"
fi
case "$SPEC" in
  mtp)      set -- "$@" --spec mtp --draft-tokens "$DRAFT"
            [ "$ADAPTIVE" = "1" ] && set -- "$@" --adaptive-mtp ;;
  dflash2)  set -- "$@" --spec dflash2 --draft-tokens "$DRAFT" --draft-min-p 0.7 ;;
esac

exec "$BIN" "$MODEL" \
	--ngram-table "$TABLE" \
	--port "$PORT" \
	--max-context "$CTX" \
	--max-concurrency "$LANES" \
	--kv-capacity "$CAP" \
	--kv-dtype "$KV" \
	--kv-resident "${KV_RESIDENT:-auto}" \
	--prefill-chunk ${PREFILL_CHUNK:-4096} \
	--expert-residency "${RESIDENCY:-host}" \
	--host-cache-mib "$HOST_CACHE" \
	--ngram-io "$NGIO" \
	--fast-prefill-kernel \
	"$@"
