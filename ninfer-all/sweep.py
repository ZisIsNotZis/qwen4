#!/usr/bin/env python3
"""Run many ninfer-serve configs sequentially through bench.py and tabulate.
  ./sweep.py screen     # fast screening: c1_short,c8_short,c1_32k
  ./sweep.py full LABEL # full curve for one config from CONFIGS
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

B = "--max-context 65536 --max-concurrency 8 --kv-dtype rk8v4 --prefill-chunk 2048 --kv-resident 8192 --expert-residency disk --host-cache-mib 2048 --fast-prefill-kernel"
# Already refuted in REPORT.md 5: keep them for the record, but out of the default screen.
REJECTED = {"s_cudagraph", "s_res0", "s_tailskip", "s_mapped", "s_adapt", "s_ngramram"}

# label -> (flags, model-env)
CONFIGS = {
 "s_base":        (B, ""),
 "s_cudagraph":   (B + " --cuda-graph", ""),
 "s_adapt":       (B + " --expert-cache-adaptive", ""),
 "s_tailskip":    (B + " --expert-tail-skip", ""),
 "s_mapped":      (B + " --expert-misses mapped", ""),
 "s_staged":      (B + " --expert-misses staged", ""),
 "s_dma25":       (B + " --expert-dma-share 0.25", ""),
 "s_dma50cpu":    (B + " --expert-dma-share 0.5 --expert-cpu-threads 8", ""),
 "s_kvint8":      (B.replace("rk8v4", "int8"), ""),
 "s_kvrk4":       (B.replace("rk8v4", "rk4v4"), ""),
 "s_kvnvfp4":     (B.replace("rk8v4", "nvfp4"), ""),
 "s_kvrk4e8":     (B.replace("rk8v4", "rk4v4-e8"), ""),
 "s_res0":        (B.replace("--kv-resident 8192", "--kv-resident 0"), ""),
 "s_res16384":    (B.replace("--kv-resident 8192", "--kv-resident 16384"), ""),
 "s_chunk4096":   (B.replace("--prefill-chunk 2048", "--prefill-chunk 4096"), ""),
 "s_concurrent":  (B + " --concurrent-prefill", ""),
 "s_hc4096":      (B.replace("--host-cache-mib 2048", "--host-cache-mib 4096"), ""),
 "s_hc1024":      (B.replace("--host-cache-mib 2048", "--host-cache-mib 1024"), ""),
 "s_ngramram":    (B + " --ngram-residency ram", ""),
 "s_lmheadq6":    (B + " --lm-head-q6 --embedding-q6", ""),
 "s_mtp2":        (B + " --spec mtp --draft-tokens 2", ""),
 "s_mtp2_32k":    (B + " --spec mtp --draft-tokens 2", ""),
 "s_iq4":         (B, "IQ4"),
 "s_capauto":     (B.replace("--fast-prefill-kernel", "--fast-prefill-kernel --kv-capacity auto --kv-headroom-mib 700"), ""),
 "s_routebias10": (B + " --expert-route-bias 0.1", ""),
 "s_prefbuf1":    (B + " --expert-prefill-buffers 1", ""),
 "s_ctx128k":     (B.replace("--max-context 65536","--max-context 131072") + " --kv-capacity 1048576", ""),
}
SCREEN = "c1_short,c8_short,c1_32k"
FULL = "c1_short,c2_short,c4_short,c8_short,c1_32k,c2_32k,c4_32k,c8_32k,c1_64k,resume,extend,shared4"

def run(label, scen, flags=None, model=""):
    flags = flags or CONFIGS[label][0]
    model = model or CONFIGS[label][1]
    env = dict(os.environ)
    if model == "IQ4":
        env["MODEL"] = "/home/z/ninfer-all/models/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer"
    print(f"\n=== {label} ===\n{flags}", flush=True)
    # warm the page cache of the artifact this run will actually use
    warm = env.get("MODEL", "/home/z/ninfer-all/models/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer")
    subprocess.run(f"cat {warm} > /dev/null", shell=True)
    try:
        r = subprocess.run([os.path.join(HERE, "bench.py"), "--label", label, "--flags", flags, "--scen", scen],
                           env=env, capture_output=True, text=True, timeout=420)
    except subprocess.TimeoutExpired as e:
        subprocess.run(["pkill","-x","ninfer-serve"])
        print("TIMEOUT", label, flush=True)
        json.dump({"label": label, "flags": flags, "vram": "0", "timeout": True, "rows": []},
                  open(os.path.join(RESULTS, f"{label}.json"),"w"))
        return False
    sys.stdout.write(r.stdout[-3000:]); sys.stdout.write(r.stderr[-1500:])
    return r.returncode == 0

def table(labels):
    print("\n| config | c1_short | c8_short | c8 agg | c1_32k prefill | c1_32k decode | 32K prefill agg | 8x32K agg | vram |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for l in labels:
        p = os.path.join(RESULTS, f"{l}.json")
        if not os.path.exists(p): print(f"| {l} | FAILED | | | | | | | |"); continue
        if json.load(open(p)).get("timeout"): print(f"| {l} | TIMEOUT | | | | | | | |"); continue
        d = json.load(open(p)); rows = {r["scenario"]: r for r in d["rows"]}
        def g(s, f, dflt=""):
            r = rows.get(s); return f(r) if r else dflt
        one = lambda s: (f"{g(s, lambda r: r['reqs'][0]['decode_tps']):.1f}" if s in rows else "")
        print(f"| {l} | {one('c1_short')} | {one('c8_short')} | {g('c8_short', lambda r: round(r['agg_tps'],1))} | "
              f"{g('c1_32k', lambda r: round(r['prefill_agg']))} | {one('c1_32k')} | "
              f"{g('c8_32k', lambda r: round(r['prefill_agg']))} | {g('c8_32k', lambda r: round(r['agg_tps'],1))} | {d['vram'].split()[0]} |")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "screen"
    if mode == "screen":
        skip = sys.argv[2:]
        labels = [l for l in CONFIGS if l != "s_mtp2_32k" and l not in REJECTED and l not in skip]
        for l in labels:
            try: run(l, SCREEN)
            except Exception as e: print("EXC", l, e)
    elif mode == "full":
        for l in sys.argv[2:]:
            try: run(l, FULL)
            except Exception as e: print("EXC", l, e)
    elif mode == "table":
        table(sys.argv[2:] or [l for l in CONFIGS])
