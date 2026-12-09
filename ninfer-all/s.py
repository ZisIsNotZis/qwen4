#!/usr/bin/env python3
"""Serve + benchmark with a fixed cache protocol and engine-side counters.

  ./s.py --label ctrl_iq1 --model IQ1_S --scen c1_short,c8_short,c1_32k,c8_32k
  ./s.py --label x --model IQ3_XXS --flags "--prefill-chunk 4096" ...

Protocol (see AGENTS.md):
  1. fadvise DONTNEED every artifact except the target model + table (page cache <= target).
  2. read the target artifact + table into page cache (cat > /dev/null).
  3. start the server, 3 x 128-token warmups.
  4. scenarios in the order given.
Evidence per scenario: client wall, sum(gen)/wall, per-stream decode, prefill rate,
/stats deltas (experts, ngram_table, context_cache), /proc/<pid>/io read_bytes delta.
"""
import argparse, json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/z/ninfer-all/models"
BIN = "/home/z/ninfer-all/build/apps/ninfer-serve"
TABLE = f"{ROOT}/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer"
MODELS = {
    "IQ1_S": (f"{ROOT}/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer", "IQ4_NL"),
    "IQ3_XXS": (f"{ROOT}/Qwen4-35B-A3B-UD-IQ3_XXS-ninfer-v3.ninfer", "IQ4_NL"),
    "IQ3_XXS_D2": (f"{ROOT}/Qwen4-35B-A3B-UD-IQ3_XXS-dflash2-ninfer-v3.ninfer", "IQ4_NL"),
    "IQ4_XS": (f"{ROOT}/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer", "IQ4_NL"),
}
RESULTS = os.path.join(HERE, "results")
LOGS = os.path.join(HERE, "logs")
os.makedirs(RESULTS, exist_ok=True); os.makedirs(LOGS, exist_ok=True)

P = json.load(open(os.path.join(HERE, "prompts.json")))
LONG = [x["text"] for x in P["prompts"]]
LONG64 = [x["text"] for x in P["long64"]]
SHORT = [x["text"] for x in P["short"]]
SHARED = [(P["shared"]["prefix"] + (s["text"] if isinstance(s, dict) else s)) for s in P["shared"]["suffixes"]]
LONG64X8 = [LONG[i] + "\n\n" + LONG[i + 1] for i in range(0, 16, 2)]
RESUME = LONG[0]
GEN32 = 128
CONV_FOLLOW = ("\n\nObservation: the test run failed with exit code 1.\n\n"
               "Task: explain the failure in one paragraph and patch it.")


def scen(name):
    if name == "c1_32k":  return [(LONG[0], GEN32)]
    if name == "c2_32k":  return [(LONG[1], GEN32), (LONG[3], GEN32)]
    if name == "c4_32k":  return [(LONG[i], GEN32) for i in (3, 7, 5, 2)]
    if name == "c8_32k":  return [(LONG[i], GEN32) for i in (7, 15, 9, 12, 4, 6, 10, 14)]
    if name == "c1_short": return [(SHORT[0], 256)]
    if name == "c2_short": return [(SHORT[i], 256) for i in (10, 11)]
    if name == "c4_short": return [(SHORT[i], 256) for i in (12, 13, 14, 15)]
    if name == "c8_short": return [(SHORT[i], 256) for i in range(8)]
    if name == "c12_short": return [(SHORT[i], 256) for i in range(12)]
    if name == "c16_short": return [(SHORT[i], 256) for i in range(16)]
    if name == "c1_64k":  return [(LONG64[0], 64)]
    if name == "c4_64k":  return [(LONG64[i], 64) for i in (0, 1, 2, 0)]
    if name == "c8_64k_x": return [(p, 64) for p in LONG64X8]
    if name == "conv8a":  return [(p, 64) for p in LONG64X8]
    if name == "conv8b":  return [(p + CONV_FOLLOW, 64) for p in LONG64X8]
    if name == "conv32a": return [(LONG[i], GEN32) for i in (7, 15, 9, 12, 4, 6, 10, 14)]
    if name == "conv32b": return [(LONG[i] + CONV_FOLLOW, GEN32) for i in (7, 15, 9, 12, 4, 6, 10, 14)]
    if name == "resume":  return [(RESUME, 64), (RESUME, 64)]
    if name == "extend":  return [(RESUME, 32), (RESUME + CONV_FOLLOW, 64)]
    if name == "shared4": return [(t, GEN32) for t in SHARED[:4]]
    if name == "shared8": return [(t, GEN32) for t in SHARED[:8]]
    raise SystemExit("unknown scenario " + name)

SEQ = {"resume", "extend"}
PORT = int(os.environ.get("PORT", 8080))
BASE = f"http://127.0.0.1:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(OPENER.open(req, timeout=timeout))


def get(path, timeout=60):
    return json.load(OPENER.open(BASE + path, timeout=timeout))


def chat(prompt, max_tokens):
    t0 = time.time()
    d = post("/v1/chat/completions", {"model": "qwen4-35b-a3b",
             "messages": [{"role": "user", "content": prompt}],
             "max_tokens": max_tokens, "temperature": 0.0,
             "chat_template_kwargs": {"enable_thinking": False}})
    wall = time.time() - t0
    t = d["timings"]
    return {"wall": round(wall, 3), "ttft": round(t["prompt_ms"] / 1000.0, 3),
            "prompt_n": t["prompt_n"], "cache_n": t["cache_n"],
            "prefill_tps": round(t["prompt_per_second"], 1),
            "gen_n": t["predicted_n"], "decode_tps": round(t["predicted_per_second"], 2),
            "gen_ms": round(t["predicted_ms"], 1),
            "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted")}


UTIL = []


def sample_util(stop):
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,clocks.sm,power.draw",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
            if out:
                UTIL.append([float(x) for x in out.split(",")])
        except Exception:
            pass
        stop.wait(0.5)


def run_scen(name, util=False):
    items = scen(name)
    t0 = time.time()
    if util:
        import threading
        stop = threading.Event()
        th = threading.Thread(target=sample_util, args=(stop,), daemon=True)
        th.start()
    if name in SEQ:
        res = [chat(p, mt) for p, mt in items]
        if name == "resume":
            time.sleep(2)
    else:
        with ThreadPoolExecutor(len(items)) as ex:
            futs = [ex.submit(chat, p, mt) for p, mt in items]
            res = [f.result() for f in futs]
    wall = time.time() - t0
    if util:
        stop.set(); th.join()
    gen = sum(r["gen_n"] for r in res)
    return {"scenario": name, "n": len(items), "wall": round(wall, 2),
            "agg_tps": round(gen / wall, 2) if wall else 0,
            "prefill_agg": round(sum(r["prompt_n"] for r in res) / wall, 1),
            "prompt_tokens": sum(r["prompt_n"] for r in res),
            "cached_tokens": sum(r["cache_n"] for r in res),
            "decode_sum": round(sum(r["decode_tps"] for r in res), 1),
            "util": ([round(sum(u[i] for u in UTIL) / len(UTIL), 1) for i in range(4)] if UTIL else None),
            "reqs": res}


def flat(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{prefix}{k}."))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix[:-1]] = d
    return out


def stats():
    try:
        return flat(get("/stats"))
    except Exception:
        return {}


def sdiff(a, b):
    out = {}
    for k in b:
        if k in a and isinstance(b[k], (int, float)) and isinstance(a[k], (int, float)):
            d = b[k] - a[k]
            if d:
                out[k] = d
    return out


def proc_io(pid):
    d = {}
    try:
        for line in open(f"/proc/{pid}/io"):
            k, v = line.split(":")
            d[k.strip()] = int(v)
    except Exception:
        pass
    return d


def meminfo():
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        d[k] = int(v.split()[0]) // 1024
    return d


def evict(keep):
    for f in os.listdir(ROOT):
        p = os.path.join(ROOT, f)
        rp = os.path.realpath(p)
        if not rp.endswith(".ninfer") or rp in keep:
            continue
        subprocess.run([sys.executable, os.path.join(HERE, "experiments", "evict.py"), rp])


def start(model_path, table, flags, log):
    subprocess.run(["pkill", "-x", "ninfer-serve"])
    time.sleep(1)
    evict({os.path.realpath(model_path), os.path.realpath(table)})
    sys.stdout.write("filling page cache ... "); sys.stdout.flush()
    t0 = time.time()
    for p in (model_path, table):
        subprocess.run(f"cat {p} > /dev/null", shell=True)
    print(f"{time.time()-t0:.1f}s  {json.dumps({k: meminfo()[k] for k in ('MemTotal','MemFree','MemAvailable','Cached','SwapFree')})}")
    cmd = [BIN, model_path] + (["--ngram-table", table] if table else []) + ["--port", str(PORT)] + flags.split()
    f = open(log, "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    for _ in range(2400):
        if proc.poll() is not None:
            raise SystemExit("server died: " + open(log).read()[-2000:])
        try:
            OPENER.open(BASE + "/health", timeout=2).read(); break
        except Exception:
            time.sleep(0.25)
    return proc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="IQ1_S")
    ap.add_argument("--flags", default="")
    ap.add_argument("--scen", default="c1_short,c8_short,c1_32k,c8_32k")
    ap.add_argument("--no-table", action="store_true")
    ap.add_argument("--keep", action="store_true", help="leave the server running")
    ap.add_argument("--no-server", action="store_true")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--util", action="store_true")
    a = ap.parse_args()

    model_path, _ = MODELS[a.model]
    table = None if a.no_table else TABLE
    log = os.path.join(LOGS, a.label + ".log")
    if a.no_server:
        proc = None
        print(f"[{a.label}] using the running server")
    else:
        proc, ready = start(model_path, table, a.flags, log)
        print(f"[{a.label}] ready in {ready:.1f}s")
    pid = proc.pid if proc else int(subprocess.run(["pgrep", "-x", "ninfer-serve"],
                                                  capture_output=True, text=True).stdout.split()[0])
    for _ in range(a.warm):
        chat("Warm the expert cache with a typical code request: write a Python function that merges two sorted lists.", 128)

    rows = []
    for s in a.scen.split(","):
        st0, io0 = stats(), proc_io(pid)
        r = run_scen(s, a.util)
        st1, io1 = stats(), proc_io(pid)
        r["stats"] = sdiff(st0, st1)
        r["disk_mib"] = round((io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / 2**20, 1)
        r["vram_mib"] = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                          capture_output=True, text=True).stdout.strip().split()[0])
        rows.append(r)
        per = [x["decode_tps"] for x in r["reqs"]]
        print(f"[{a.label}] {s:<10} wall={r['wall']:>7.2f}s agg={r['agg_tps']:>7.2f} "
              f"prefill={r['prefill_agg']:>7.0f} prompt={r['prompt_tokens']:>7} cached={r['cached_tokens']:>7} "
              f"disk={r['disk_mib']:>8.0f}MiB dec={[round(p,1) for p in per]}", flush=True)
        if r["stats"]:
            print(f"           stats: {json.dumps(r['stats'])}", flush=True)

    out = {"label": a.label, "model": model_path, "flags": a.flags, "table": table,
           "mem_after_fill": {k: meminfo()[k] for k in ("MemTotal", "MemFree", "MemAvailable", "Cached", "SwapFree")},
           "rows": rows}
    json.dump(out, open(os.path.join(RESULTS, f"{a.label}.json"), "w"), indent=1)
    if proc and not a.keep:
        subprocess.run(["pkill", "-x", "ninfer-serve"]); time.sleep(1)
    print(f"[{a.label}] vram={rows[-1]['vram_mib']}MiB")


main()
