import json,sys,urllib.request,time
P=sys.argv[1] if len(sys.argv)>1 else "8080"
def req(prompt, mt=200, mn=40):
    body=json.dumps({"model":"qwen4-35b-a3b","messages":[{"role":"user","content":prompt}],
      "max_tokens":mt,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}).encode()
    r=urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{P}/v1/chat/completions",body,{"Content-Type":"application/json"}),timeout=900)
    return json.load(r)
pr="Write a Python function that merges two sorted lists in place, then explain the complexity."
out=[]
for i in range(2):
    t0=time.time(); d=req(pr); t=d["timings"]
    out.append((round(t["predicted_per_second"],1), round(t["prompt_per_second"],1), t["prompt_n"], t["cache_n"], round(time.time()-t0,2)))
print("decode_tps,prefill_tps,prompt_n,cache_n,wall:",out)
