#!/usr/bin/env python3
"""Benchmark Basalt serve on the same scenarios and the same measurement definitions as
../ninfer-all/bench.py and ../llama.cpp/bench.py.

  ./bench.py --label NAME --flags "--kv int8 --max-context 32768 --max-running 8" --scen c1_short,c8_short

Same口径 as the other tracks:
  聚合  = sum(generated) / wall            (client wall, includes prefill and queueing)
  每流  = timings.predicted_per_second     (server decode time, no queueing)
  TTFT  = timings.prompt_ms                (server prompt read, no queueing)
  cache_n > 0  =>  the row is not cold.
"""
import argparse, json, os, re, signal, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BIN = os.environ.get("BASALT_BIN", "/home/z/basalt/bin/basalt")
PY = os.environ.get("BASALT_PY", "/home/z/.venv/bin/python")
ROOT = os.path.dirname(os.path.abspath(__file__))
PACK = os.environ.get("PACK", os.path.expanduser(
    "~/.cache/huggingface/hub/models--jesdga--Qwen4-35B-A3B-Basalt/snapshots/8d5b27684bcfd9c4950f443ac727a8802716aa4d/Qwen4-35B-A3B-NVFP4.basalt"))
PORT = int(os.environ.get("PORT", 8080))
BASE = f"http://127.0.0.1:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path, body, timeout=3600, headers=None):
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), h)
    return json.load(OPENER.open(req, timeout=timeout))


def post_retry(path, body, timeout=3600, headers=None, tries=5, gap=12):
    """The server answers 503 while it restarts an engine that failed to place its weights,
    and retries the start itself; a 503 is therefore 'not yet', not 'no'."""
    last = None
    for _ in range(tries):
        try:
            return post(path, body, timeout=timeout, headers=headers)
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (503, 429):
                raise
        except Exception as e:            # connection refused while the engine restarts
            last = e
        time.sleep(gap)
    raise last


def chat_msgs(msgs, max_tokens, session=None):
    """A real multi-turn request: roles, not one blob.  Basalt renders the chat template and
    matches the rendered token stream against what the slot holds, so a continuation only hits
    if the assistant turn is sent back in its own role."""
    t0 = time.time()
    body = {"model": "qwen4", "messages": msgs, "max_tokens": max_tokens,
            "temperature": 0.0, "enable_thinking": False}
    hdr = {"x-session-id": session} if session else {}
    d = post_retry("/v1/chat/completions", body, headers=hdr)
    wall = time.time() - t0
    t = d.get("timings") or {}
    try:
        text = d["choices"][0]["message"]["content"] or ""
    except Exception:
        text = ""
    return {"text": text, "wall": wall, "ttft": (t.get("prompt_ms") or 0) / 1000.0,
            "prompt_n": t.get("prompt_n", 0), "cache_n": t.get("cache_n", 0),
            "prefill_tps": t.get("prompt_per_second") or 0.0,
            "gen_n": t.get("predicted_n", 0), "decode_tps": t.get("predicted_per_second") or 0.0,
            "gen_ms": t.get("predicted_ms", 0)}


def chat(prompt, max_tokens, session=None):
    t0 = time.time()
    body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "enable_thinking": False}
    hdr = {"x-session-id": session} if session else {}
    d = post_retry("/v1/chat/completions", body, headers=hdr)
    wall = time.time() - t0
    t = d.get("timings") or {}
    try:
        text = d["choices"][0]["message"]["content"] or ""
    except Exception:
        text = ""
    return {"text": text, "wall": wall, "ttft": (t.get("prompt_ms") or 0) / 1000.0,
            "prompt_n": t.get("prompt_n", 0), "cache_n": t.get("cache_n", 0),
            "prefill_tps": t.get("prompt_per_second") or 0.0,
            "gen_n": t.get("predicted_n", 0), "decode_tps": t.get("predicted_per_second") or 0.0,
            "gen_ms": t.get("predicted_ms", 0)}


# ---------- scenarios: identical text to ninfer-all/bench.py ----------
P = json.load(open("/home/z/qwen4/ninfer-all/prompts.json"))
LONG = [x["text"] for x in P["prompts"]]
LONG64 = [x["text"] for x in P["long64"]]
SHORT = [x["text"] for x in P["short"]]
BIG128 = "\n\n".join(LONG[0:4])
LONG64X8 = [LONG[i] + "\n\n" + LONG[i + 1] for i in range(0, 16, 2)]
RESUME = LONG[0]
SHARED = [(P["shared"]["prefix"] + (s["text"] if isinstance(s, dict) else s)) for s in P["shared"]["suffixes"]]
GEN32 = 128
CONV_FOLLOW = ("\n\nObservation: the test run failed with exit code 1.\n\n"
               "Task: explain the failure in one paragraph and patch it.")
_COPY_SRC = open("/home/z/llama.cpp/tools/server/server-context.cpp").read()[1800:4400]
COPY_PROMPT = ("Here is a file from the repository:\n\n```cpp\n" + _COPY_SRC +
               "\n```\n\nTask: apply this edit — rename every `slot_` prefix to `lane_`. "
               "Answer with the complete file, no commentary.")


def scen(name):
    if name == "c1_32k":  return [(LONG[0], GEN32)]
    if name == "c2_32k":  return [(LONG[1], GEN32), (LONG[3], GEN32)]
    if name == "c4_32k":  return [(LONG[i], GEN32) for i in (3, 7, 5, 2)]
    if name == "c8_32k":  return [(LONG[i], GEN32) for i in (7, 15, 9, 12, 4, 6, 10, 14)]
    if name == "c16_32k": return [(LONG[i], GEN32) for i in range(16)]
    if name == "c1_short": return [(SHORT[0], 256)]
    if name == "c2_short": return [(SHORT[i], 256) for i in (10, 11)]
    if name == "c4_short": return [(SHORT[i], 256) for i in (12, 13, 14, 15)]
    if name == "c8_short": return [(SHORT[i], 256) for i in range(8)]
    if name == "c16_short": return [(SHORT[i], 256) for i in range(16)]
    if name == "c1_64k":  return [(LONG64[0], 64)]
    if name == "c1_128k": return [(BIG128, 64)]
    if name == "c4_64k":  return [(LONG64[i], 64) for i in (0, 1, 2, 0)]
    if name == "c8_64k":  return [(LONG64[i % 3], 64) for i in range(8)]
    if name == "c8_64k_x": return [(p, 64) for p in LONG64X8]
    if name == "conv8a":  return [(p, 64) for p in LONG64X8]
    if name == "conv8b":  return [(p + CONV_FOLLOW, 64) for p in LONG64X8]
    if name == "conv4a":  return [(LONG[i], GEN32) for i in (3, 7, 5, 2)]
    if name == "conv4b":  return [(LONG[i] + CONV_FOLLOW, GEN32) for i in (3, 7, 5, 2)]
    # the same two turns with session affinity (x-session-id), which is how an agent client
    # names its conversations: the next turn must land in the slot that holds the KV
    if name == "conv4a_s": return [(LONG[i], GEN32, f"agent{k}") for k, i in enumerate((3, 7, 5, 2))]
    if name == "conv4b_s": return [(LONG[i] + CONV_FOLLOW, GEN32, f"agent{k}") for k, i in enumerate((3, 7, 5, 2))]

    if name == "conv32a": return [(LONG[i], GEN32) for i in (7, 15, 9, 12, 4, 6, 10, 14)]
    if name == "conv32b": return [(LONG[i] + CONV_FOLLOW, GEN32) for i in (7, 15, 9, 12, 4, 6, 10, 14)]
    if name == "copy1":   return [(COPY_PROMPT, 300)]
    if name == "copy4":   return [(COPY_PROMPT, 300)] * 4
    if name == "resume":  return [(RESUME, 64), (RESUME, 64)]
    if name == "shared4": return [(t, GEN32) for t in SHARED[:4]]
    if name == "extend":  return [(RESUME, 32), (RESUME + CONV_FOLLOW, 64)]
    raise SystemExit("unknown scenario " + name)


SCEN_FLAGS = {"resume": "sequential", "extend": "sequential"}


CONV_IDXS = {"conv4t": (3, 7, 5, 2), "conv3": (3, 7, 5, 2),
             "conv8": tuple(range(8)), "conv12": tuple(range(12)), "conv20": tuple(range(20))}


CONV_IDXS["conv8_64k"] = tuple(range(8))
TURNS = {"conv4t": 2, "conv3": 3, "conv8": 2, "conv12": 2, "conv20": 2, "conv8_64k": 2}


def _row(tag, res, wall):
    return {"scenario": tag, "n": len(res), "wall": round(wall, 2),
            "failed": sum(1 for r in res if not r.get("gen_n")),
            "agg_tps": round(sum(r["gen_n"] for r in res) / wall if wall else 0, 2),
            "prefill_agg": round(sum(r["prompt_n"] for r in res) / wall, 1) if wall else 0,
            "prompt_tokens": sum(r["prompt_n"] for r in res),
            "cached_tokens": sum(r["cache_n"] for r in res),
            "reqs": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "text"}
                     for r in res]}


def run_conv_turns(name):
    """Turn 1 of every conversation, then each later turn as real messages
    (user / assistant / user ...), the way an agent client sends them, with session affinity."""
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
        rows.append(_row(f"{name}_turn{turn}", res, wall))
        for k, r in enumerate(res):
            convs[k] = convs[k] + [{"role": "assistant", "content": r["text"]},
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
        for it in items:
            p, mt = it[0], it[1]
            res.append(chat(p, mt, it[2] if len(it) > 2 else None))
            if name == "resume":
                time.sleep(3)
    else:
        with ThreadPoolExecutor(len(items)) as ex:
            res = [f.result() for f in [ex.submit(chat, it[0], it[1], it[2] if len(it) > 2 else None)
                                        for it in items]]
    wall = time.time() - t0
    gen = sum(r["gen_n"] for r in res)
    failed = [r for r in res if not r.get("gen_n")]
    return {"scenario": name, "n": len(items), "wall": round(wall, 2),
            "failed": len(failed),
            "agg_tps": round(gen / wall if wall else 0, 2),
            "prefill_agg": round(sum(r["prompt_n"] for r in res) / wall, 1),
            "prompt_tokens": sum(r["prompt_n"] for r in res),
            "cached_tokens": sum(r["cache_n"] for r in res),
            "reqs": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in res]}


def stop_all():
    subprocess.run(["pkill", "-f", "serve.server"], capture_output=True)
    subprocess.run(["pkill", "-x", "basalt"], capture_output=True)
    time.sleep(2)


def build_id():
    try:
        return subprocess.run([BIN, "--version"], capture_output=True, text=True,
                              timeout=20).stdout.strip().splitlines()[0][:80]
    except Exception:
        return "unknown"


def start(flags, log):
    stop_all()
    # No `cat` warm: the pack is 32 GiB against 26 GB of RAM, so a full read evicts its own
    # head and costs ~2 min per start.  The engine's own load reads the 19.6 GiB it needs
    # sequentially (5-30 s in the measured runs), and inside a ladder the previous run has
    # already left that part hot.  WARM=1 restores the old behaviour for a cold-cache run.
    if os.environ.get("WARM") == "1":
        subprocess.run(f"cat {PACK} > /dev/null", shell=True)
    cmd = [BIN, "serve", PACK, "--python", PY, "--port", str(PORT)] + flags.split()
    f = open(log, "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(4000):
        if proc.poll() is not None:
            raise SystemExit("server died: " + open(log).read()[-3000:])
        try:
            OPENER.open(BASE + "/health", timeout=2).read()
            break
        except Exception:
            time.sleep(0.25)
    return proc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--flags", default="--kv int8 --max-context 32768 --max-running 8")
    ap.add_argument("--scen", default="c1_short,c8_short,c1_32k,c8_32k")
    ap.add_argument("--no-server", action="store_true")
    ap.add_argument("--load-timeout", type=int, default=1800)
    a = ap.parse_args()
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    os.makedirs(f"{ROOT}/logs", exist_ok=True)
    log = f"{ROOT}/logs/{a.label}.log"
    proc = None
    if not a.no_server:
        proc, ready = start(a.flags, log)
        print(f"[{a.label}] server ready in {ready:.1f}s", flush=True)
        t0 = time.time()
        try:
            r = chat("Warm the expert cache with a typical code request: write a Python function that merges two sorted lists.", 128)
            print(f"[{a.label}] first request done in {time.time()-t0:.1f}s (load+read) cache_n={r['cache_n']}", flush=True)
            for _ in range(2):
                chat("Warm the expert cache with a typical code request: write a Python function that merges two sorted lists.", 128)
        except Exception as e:
            print(f"[{a.label}] WARM FAILED: {type(e).__name__} {e}", flush=True)
            if proc:
                stop_all()
            json.dump({"label": a.label, "build": build_id(), "model": PACK, "flags": a.flags, "vram": "",
                       "rows": [], "error": f"{type(e).__name__}: {e}"},
                      open(f"{ROOT}/results/{a.label}.json", "w"), indent=1)
            raise SystemExit(1)
    else:
        print(f"[{a.label}] using running server", flush=True)
    rows = []
    for s in a.scen.split(","):
        r = run_scen(s)
        if isinstance(r, list):          # a multi-turn scenario returns one row per turn
            rows.extend(r)
            for rr in r:
                print(f"[{a.label}] {rr['scenario']:<16} wall={rr['wall']:>7.2f}s agg={rr['agg_tps']:>7.2f}t/s "
                      f"prefill={rr['prefill_agg']:>8.0f} prompt_tok={rr['prompt_tokens']:>7} "
                      f"cached={rr['cached_tokens']:>7} streams={[round(x['decode_tps'],1) for x in rr['reqs']]}", flush=True)
            continue
        rows.append(r)
        per = [x["decode_tps"] for x in r["reqs"]]
        print(f"[{a.label}] {s:<9} wall={r['wall']:>7.2f}s agg={r['agg_tps']:>7.2f}t/s "
              f"prefill={r['prefill_agg']:>8.0f} prompt_tok={r['prompt_tokens']:>7} cached={r['cached_tokens']:>7} "
              f"streams={[round(p, 1) for p in per]}", flush=True)
    mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    json.dump({"label": a.label, "model": PACK, "flags": a.flags, "vram": mem, "rows": rows},
              open(f"{ROOT}/results/{a.label}.json", "w"), indent=1)
    if proc:
        stop_all()
    print(f"[{a.label}] vram={mem}")


main()
