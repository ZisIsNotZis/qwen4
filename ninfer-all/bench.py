#!/usr/bin/env python3
"""Benchmark ninfer-serve: scenarios x configs, with telemetry. Usage:
  ./bench.py --label NAME [--flags "--max-context 65536 ..."] [--scen c1_32k,c8_32k]
"""
import argparse, json, os, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BIN = "/home/z/ninfer-all/build/apps/ninfer-serve"
ROOT = "/home/z/ninfer-all/models"
MODEL = os.environ.get("MODEL", f"{ROOT}/Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer")  # same default as start.sh
NG = os.environ.get("NGRAM", f"{ROOT}/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer")
PORT = int(os.environ.get("PORT", 8080))
BASE = f"http://127.0.0.1:{PORT}"

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never use a proxy for loopback

def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(OPENER.open(req, timeout=timeout))

def chat(prompt, max_tokens, session=None):
    return chat_msgs([{"role": "user", "content": prompt}], max_tokens, session)


def chat_msgs(msgs, max_tokens, session=None):
    """A real multi-turn request: roles + session id, the same construction basalt/bench.py uses,
    so the two engines see the same request shape (needed for a matched warm-prefix arm)."""
    t0 = time.time()
    body = {"model": "qwen4-35b-a3b", "messages": msgs, "max_tokens": max_tokens,
            "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json",
                                  **({"x-session-id": session} if session else {})})
    d = json.load(OPENER.open(req, timeout=3600))
    wall = time.time() - t0
    t = d["timings"]
    return {"wall": wall, "ttft": t["prompt_ms"] / 1000.0, "prompt_n": t["prompt_n"],
            "cache_n": t["cache_n"], "prefill_tps": t["prompt_per_second"],
            "gen_n": t["predicted_n"], "decode_tps": t["predicted_per_second"],
            "gen_ms": t["predicted_ms"],
            "text": ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""}

# ---------- scenarios ----------
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)
P = json.load(open(os.path.join(HERE, "prompts.json")))
LONG = [x["text"] for x in P["prompts"]]
LONG64 = [x["text"] for x in P["long64"]]
SHORT = [x["text"] for x in P["short"]]
BIG128 = "\n\n".join(LONG[0:4])
# Eight 64K prompts, each a distinct pair of 32K slices -> no shared prefix, no repeats.
# (long64[] has only 3 entries; c4_64k/c8_64k therefore repeat prompts and go warm.)
LONG64X8 = [LONG[i] + "\n\n" + LONG[i + 1] for i in range(0, 16, 2)]
RESUME = LONG[0]
SHARED = [(P["shared"]["prefix"] + (s["text"] if isinstance(s, dict) else s)) for s in P["shared"]["suffixes"]]
GEN32 = 128
# Second turn of an agent conversation: the same 8 sessions are asked to continue.
CONV_FOLLOW = ("\n\nObservation: the test run failed with exit code 1.\n\n"
               "Task: explain the failure in one paragraph and patch it.")

# Agent copy task: a tool-result-sized code block to re-emit (copy drafting's home turf)
_COPY_SRC = open("/home/z/llama.cpp/tools/server/server-context.cpp").read()[1800:4400]
COPY_PROMPT = ("Here is a file from the repository:\n\n```cpp\n" + _COPY_SRC +
               "\n```\n\nTask: apply this edit — rename every `slot_` prefix to `lane_`. "
               "Answer with the complete file, no commentary.")

def scen(name):
    if name == "c1_32k":  return [(LONG[0], GEN32)]
    if name == "c2_32k":  return [(LONG[1], GEN32), (LONG[3], GEN32)]
    if name == "c4_32k":  return [(LONG[i], GEN32) for i in (3, 7, 5, 2)]
    if name == "c8_32k":  return [(LONG[i], GEN32) for i in (7, 15, 9, 12, 4, 6, 10, 14)]
    if name == "c1_short": return [(SHORT[0], 256)]
    if name == "c2_short": return [(SHORT[i], 256) for i in (10, 11)]
    if name == "c4_short": return [(SHORT[i], 256) for i in (12, 13, 14, 15)]
    if name == "c8_short": return [(SHORT[i], 256) for i in range(8)]
    if name == "c16_short": return [(SHORT[i], 256) for i in range(16)]
    if name == "c1_64k":  return [(LONG64[0], 64)]
    if name == "c1_128k": return [(BIG128, 64)]
    if name == "c4_64k":  return [(LONG64[i], 64) for i in (0,1,2,0)]
    if name == "c8_64k":  return [(LONG64[i%3], 64) for i in range(8)]
    if name == "c8_64k_x": return [(p, 64) for p in LONG64X8]
    if name == "conv8a":  return [(p, 64) for p in LONG64X8]
    if name == "conv8b":  return [(p + CONV_FOLLOW, 64) for p in LONG64X8]
    if name == "conv8":   return [(LONG[i], GEN32) for i in CONV_IDXS[name]]
    if name == "conv32a": return [(LONG[i], GEN32) for i in (7, 15, 9, 12, 4, 6, 10, 14)]
    if name == "conv32b": return [(LONG[i] + CONV_FOLLOW, GEN32) for i in (7, 15, 9, 12, 4, 6, 10, 14)]
    if name == "copy1":   return [(COPY_PROMPT, 300)]
    if name == "copy4":   return [(COPY_PROMPT, 300)] * 4
    if name == "resume":  return [(RESUME, 64), (RESUME, 64)]
    if name == "shared4": return [(t, GEN32) for t in SHARED[:4]]
    if name == "extend":  return [(RESUME, 32), (RESUME + "\n\nObservation: the tests failed with exit code 1.\n\nTask: explain the failure and patch it.", 64)]
    raise SystemExit("unknown scenario " + name)

SCEN_FLAGS = {"resume": "sequential", "extend": "sequential"}
CONV_IDXS = {name: tuple(range(8)) for name in ("conv8", "conv8_64k")}
TURNS = dict.fromkeys(CONV_IDXS, 2)


def run_conv_turns(name):
    """Turn 1 of every conversation, then turn 2 as real messages (user / assistant / user),
    the way an agent client sends them, with session affinity."""
    idxs = CONV_IDXS[name]
    prompts = LONG64X8 if name == "conv8_64k" else [LONG[i] for i in idxs]
    convs = [[{"role": "user", "content": prompt}] for prompt in prompts]
    rows = []
    for turn in range(1, TURNS[name] + 1):
        t0 = time.time()
        with ThreadPoolExecutor(len(idxs)) as ex:
            res = [f.result() for f in [ex.submit(chat_msgs, convs[k], GEN32, f"agent{k}")
                                        for k in range(len(idxs))]]
        wall = time.time() - t0
        rows.append({"scenario": f"{name}_turn{turn}", "n": len(idxs), "wall": round(wall, 2),
                     "agg_tps": round(sum(r["gen_n"] for r in res) / wall if wall else 0, 2),
                     "prefill_agg": round(sum(r["prompt_n"] for r in res) / wall, 1) if wall else 0,
                     "prompt_tokens": sum(r["prompt_n"] for r in res),
                     "cached_tokens": sum(r["cache_n"] for r in res),
                     "reqs": [{k: (round(v, 3) if isinstance(v, float) else v)
                               for k, v in r.items() if k != "text"} for r in res]})
        for k, r in enumerate(res):
            convs[k] = convs[k] + [{"role": "assistant", "content": r.get("text") or "ok"},
                                   {"role": "user", "content": CONV_FOLLOW}]
    return rows

def run_scen(name):
    if name in CONV_IDXS:
        return run_conv_turns(name)
    items = scen(name)
    seq = SCEN_FLAGS.get(name) == "sequential"
    t0 = time.time()
    if seq:
        res = []
        for p, mt in items:
            res.append(chat(p, mt))
            time.sleep(3 if name == "resume" else 0)
    else:
        with ThreadPoolExecutor(len(items)) as ex:
            futs = [ex.submit(chat, p, mt) for p, mt in items]
            res = [f.result() for f in futs]
    wall = time.time() - t0
    gen = sum(r["gen_n"] for r in res)
    agg = gen / wall if wall else 0
    return {"scenario": name, "n": len(items), "wall": round(wall, 2),
            "agg_tps": round(agg, 2),
            "prefill_agg": round(sum(r["prompt_n"] for r in res) / wall, 1),
            "prompt_tokens": sum(r["prompt_n"] for r in res),
            "cached_tokens": sum(r["cache_n"] for r in res),
            "reqs": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in res]}

# ---------- server ----------
def start(flags, log):
    subprocess.run(["pkill", "-x", "ninfer-serve"]); time.sleep(1)
    # page-cache warm: first run after idle otherwise reads the artifact from SSD
    subprocess.run(f"cat {MODEL} > /dev/null", shell=True)
    cmd = [BIN, MODEL, "--ngram-table", NG, "--port", str(PORT)] + flags.split()
    f = open(log, "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    for _ in range(1200):
        if proc.poll() is not None: raise SystemExit("server died: " + open(log).read()[:1200])
        try:
            OPENER.open(BASE + "/health", timeout=2).read(); break
        except Exception: time.sleep(0.25)
    return proc, time.time() - t0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--flags", default="--max-context 65536 --max-concurrency 8 --kv-dtype rk4v4 --prefill-chunk 1024 --kv-resident 8192 --expert-residency disk --spec mtp --draft-tokens 3")
    ap.add_argument("--scen", default="c1_short,c8_short,c1_32k,c4_32k,c8_32k,resume,shared4")
    ap.add_argument("--no-server", action="store_true")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True); os.makedirs("logs", exist_ok=True)
    log = f"logs/{a.label}.log"
    if not a.no_server:
        proc, ready = start(a.flags, log)
        print(f"[{a.label}] server ready in {ready:.1f}s", flush=True)
        for _ in range(3):
            chat("Warm the expert cache with a typical code request: write a Python function that merges two sorted lists.", 128)
    else:
        proc = None
        print(f"[{a.label}] using running server", flush=True)
    rows = []
    for s in a.scen.split(","):
        r = run_scen(s)
        for one in (r if isinstance(r, list) else [r]):
            rows.append(one)
            per = [x["decode_tps"] for x in one["reqs"]]
            print(f"[{a.label}] {one['scenario']:<12} wall={one['wall']:>7.2f}s agg={one['agg_tps']:>7.2f}t/s "
                  f"prefill={one['prefill_agg']:>8.0f} prompt_tok={one['prompt_tokens']:>7} "
                  f"cached={one['cached_tokens']:>7} streams={[round(p,1) for p in per]}", flush=True)
    mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    json.dump({"label": a.label, "model": MODEL, "flags": a.flags, "vram": mem, "rows": rows},
              open(os.path.join(RESULTS, f"{a.label}.json"), "w"), indent=1)
    if proc:
        subprocess.run(["pkill", "-x", "ninfer-serve"]); time.sleep(1)
    print(f"[{a.label}] vram={mem}")

main()
