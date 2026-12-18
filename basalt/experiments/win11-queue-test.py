import argparse, asyncio, json, time
ap=argparse.ArgumentParser()
ap.add_argument('--n',type=int,default=1000)
ap.add_argument('--model',required=True)
ap.add_argument('--port',type=int,default=8080)
ap.add_argument('--key',default='qkaiteam')
ap.add_argument('--gen',type=int,default=1)
a=ap.parse_args()
body=json.dumps({"model":a.model,"messages":[{"role":"user","content":"Reply OK."}],"max_tokens":a.gen,"temperature":0,"enable_thinking":False}).encode()
async def one(i, sem):
    async with sem:
        t=time.monotonic()
        try:
            r,w=await asyncio.open_connection('127.0.0.1',a.port)
            req=(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {a.key}\r\n"
                 f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()+body
            w.write(req); await w.drain()
            data=await r.read()
            w.close()
            head,_,b=data.partition(b'\r\n\r\n')
            ok=b'200 OK' in head and b'"choices"' in b
            return (ok, time.monotonic()-t, '' if ok else head[:120].decode(errors='replace')+b[:120].decode(errors='replace'))
        except Exception as e:
            return (False,time.monotonic()-t,repr(e))
async def main():
    sem=asyncio.Semaphore(a.n)
    t=time.monotonic(); res=await asyncio.gather(*[one(i,sem) for i in range(a.n)]); wall=time.monotonic()-t
    ok=[x for x in res if x[0]]; bad=[x for x in res if not x[0]]
    walls=sorted(x[1] for x in res)
    print(json.dumps({"n":a.n,"ok":len(ok),"bad":len(bad),"wall":round(wall,2),"p50":round(walls[len(walls)//2],2),"p95":round(walls[int(len(walls)*0.95)],2),"max":round(walls[-1],2),"sample_bad":[x[2] for x in bad[:3]]}))
asyncio.run(main())
