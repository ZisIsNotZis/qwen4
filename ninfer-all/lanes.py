#!/usr/bin/env python3
"""N concurrent streams against a running server. lanes.py N [32k]"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
BASE="http://127.0.0.1:8080"; OP=urllib.request.build_opener(urllib.request.ProxyHandler({}))
HERE=os.path.dirname(os.path.abspath(__file__))
P=json.load(open(os.path.join(HERE,"prompts.json")))
N=int(sys.argv[1]); big=len(sys.argv)>2 and sys.argv[2]=="32k"
src=[x["text"] for x in (P["prompts"] if big else P["short"])]
gen=128 if big else 256
def ask(i):
    body={"model":"qwen4-35b-a3b","messages":[{"role":"user","content":src[i%len(src)]}],
          "max_tokens":gen,"temperature":0.0,"chat_template_kwargs":{"enable_thinking":False}}
    r=urllib.request.Request(BASE+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t0=time.time(); d=json.load(OP.open(r,timeout=3600)); t=d["timings"]
    return dict(wall=time.time()-t0,pn=t["prompt_n"],cache=t["cache_n"],
                ttft=t["prompt_ms"]/1000,pf=t["prompt_per_second"],dec=t["predicted_per_second"],n=t["predicted_n"])
t0=time.time()
with ThreadPoolExecutor(N) as ex: rs=list(ex.map(ask,range(N)))
wall=time.time()-t0
tok=sum(r["n"] for r in rs)
print(f"{N} lanes {'32k' if big else 'short'} | wall {wall:.1f}s | agg {tok/wall:.1f} tok/s | "
      f"per-stream {min(r['dec'] for r in rs):.1f}-{max(r['dec'] for r in rs):.1f} | "
      f"ttft {min(r['ttft'] for r in rs):.1f}-{max(r['ttft'] for r in rs):.1f}s | [{' '.join(f'{r[chr(100)+chr(101)+chr(99)]:.0f}' for r in rs)}]")
