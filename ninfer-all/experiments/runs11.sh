#!/bin/bash
# Pareto point #2: GSQ IQ3_S.
# Same flags as the champion on purpose -- the point of the frontier is that a tier
# does not get its own configuration. Only MODEL changes.
set -u
cd "$(dirname "$0")/.." || exit 1

SNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--WaveCut--Qwen4-35B-A3B-GSQ-RCO-IQ3_S-NInfer-v3/snapshots/*/ 2>/dev/null | head -1)
SRC="${SNAP}Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer"
LINK=/home/z/ninfer-all/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
if [ ! -f "$SRC" ]; then echo "artifact missing: $SRC"; exit 1; fi
[ -e "$LINK" ] || ln -s "$SRC" "$LINK"
export MODEL="$LINK"

B="--max-context 65536 --max-concurrency 8 --kv-capacity 524288 --kv-dtype rk8v4 --kv-resident 8192 --prefill-chunk 2048 --expert-residency disk --host-cache-mib 2048 --fast-prefill-kernel --spec mtp --draft-tokens 2 --adaptive-mtp"
./bench.py --label IQ3S --flags "$B" --scen c1_short,c8_short,c1_32k,c8_32k,c1_64k
python3 - <<'PY'
import json
d = json.load(open("results/IQ3S.json"))
print("vram", d["vram"])
for r in d["rows"]:
    per = [round(x["decode_tps"], 1) for x in r["reqs"]]
    print(f'  {r["scenario"]:9s} wall={r["wall"]:7.2f} prefill={r["prefill_agg"]:6.0f} agg={r["agg_tps"]:6.1f} per={per}')
PY
echo ALL_DONE
