#!/usr/bin/env python3
"""Context-growth probe against a running server: one stream at 8K/32K/64K/~128K,
then four concurrent 60K streams. Prints prefill tps, TTFT and decode tps."""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:8080"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, "prompts.json")))
LONG = [x["text"] for x in P["prompts"]]
L64 = [x["text"] for x in P["long64"]]
BIG = "\n\n".join(LONG[0:4])          # ~128K tokens
S4 = P["shared"]["suffixes"]

def ask(text, mt):
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": text}],
            "max_tokens": mt, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(OPENER.open(r, timeout=3600))
    t = d["timings"]
    return dict(wall=round(time.time() - t0, 1), prompt_n=t["prompt_n"], cache_n=t["cache_n"],
                ttft=round(t["prompt_ms"] / 1000, 1), prefill=round(t["prompt_per_second"]),
                decode=round(t["predicted_per_second"], 1), gen=t["predicted_n"])

def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "ctx"
    print(f"# {label}", flush=True)
    for name, text, mt in [("32K", LONG[0], 64), ("64K", L64[0], 64), ("128K", BIG, 64)]:
        try:
            r = ask(text, mt)
            print(f"{name:>5} single | prompt {r['prompt_n']:>6} | prefill {r['prefill']:>5} t/s | "
                  f"TTFT {r['ttft']:>6}s | decode {r['decode']:>5} t/s | wall {r['wall']}s", flush=True)
        except Exception as e:
            print(f"{name:>5} single | FAILED {e}", flush=True)
    # four concurrent 60K streams (distinct prompts)
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(ask, L64[i], 64) for i in range(min(4, len(L64)))]
        res = [f.result() for f in futs]
    wall = time.time() - t0
    gen = sum(r["gen"] for r in res)
    print(f"4x60K | wall {wall:.1f}s | prefill agg {sum(r['prompt_n'] for r in res)/wall:.0f} t/s | "
          f"agg {gen/wall:.1f} t/s | streams {[r['decode'] for r in res]}", flush=True)

main()
