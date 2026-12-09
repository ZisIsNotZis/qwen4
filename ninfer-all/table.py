#!/usr/bin/env python3
"""Print a compact comparison table over result labels.

  ./table.py A1_iq1_pool256k C1_mmap D1_iq1_pool512_full
Columns per row: scenario, wall, aggregate tok/s, prefill tok/s, per-stream decode, disk MiB.
The model and the flags that differ from the reference are printed per label.
"""
import json, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = ["--kv-capacity", "--kv-dtype", "--kv-resident", "--prefill-chunk", "--host-cache-mib",
        "--ngram-io", "--expert-cache-mib", "--max-concurrency", "--max-context", "--gdn-state-fp16",
        "--prefill-cublas", "--expert-dma-share", "--ngram-residency", "--adaptive-mtp"]


def flags(s):
    out = {}
    w = s.split()
    for i, t in enumerate(w):
        if t.startswith("--"):
            out[t] = w[i + 1] if i + 1 < len(w) and not w[i + 1].startswith("--") else "on"
    return out


def main(labels):
    for lab in labels:
        p = os.path.join(HERE, "results", lab + ".json")
        if not os.path.exists(p):
            print(f"{lab}: missing")
            continue
        d = json.load(open(p))
        f = flags(d["flags"])
        desc = " ".join(f"{k}={v}" for k, v in f.items() if k in REFS)
        print(f"\n== {lab}  [{os.path.basename(d['model']).replace('Qwen4-35B-A3B-','').replace('-ninfer-v3.ninfer','')}]")
        print(f"   {desc}")
        for r in d["rows"]:
            if r["scenario"] in ("c8_32k", "c8_64k_x", "c1_32k", "c4_32k"):
                rng = f"{min(x['decode_tps'] for x in r['reqs']):.0f}-{max(x['decode_tps'] for x in r['reqs']):.0f}"
            else:
                rng = "/".join(f"{x['decode_tps']:.0f}" for x in r["reqs"][:4])
            print(f"   {r['scenario']:<10} wall {r['wall']:>7.2f}s  agg {r['agg_tps']:>7.1f}  "
                  f"pre {r['prefill_agg']:>6.0f}  dec {rng:<16}  cached {r['cached_tokens']:>7}  disk {r['disk_mib']:>7.0f}MiB")


main(sys.argv[1:])
