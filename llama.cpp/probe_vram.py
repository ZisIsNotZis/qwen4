import subprocess, time, json, urllib.request, os, signal, sys, re
BIN="/home/z/llama.cpp/build/bin/llama-server"
MODEL=os.environ["MODEL"] if "MODEL" in os.environ else "/home/z/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
BASE=["-m",MODEL,"-ngl","999","-cmoe","--fit","off","--moe-cache-cpu-share","0.0","-t","2","--host","127.0.0.1","--port","8099"]
def vram():
    s=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True)
    return int(s.strip().splitlines()[0])
def probe(name, args, port=8099, settle=3):
    p=subprocess.Popen([BIN]+BASE+args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    t0=time.time()
    while time.time()-t0<180:
        try:
            if b'"ok"' in urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=2).read(): break
        except Exception: pass
        if p.poll() is not None: print(name,"DIED"); return None
        time.sleep(0.5)
    time.sleep(settle)
    v=vram()
    try: os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception: pass
    p.wait(timeout=30); time.sleep(2)
    print(f"{name:28s} vram={v} MiB  load={time.time()-t0:.1f}s", flush=True)
    return v
if __name__=="__main__":
    for spec in json.loads(sys.argv[1]):
        probe(spec["name"], spec["args"])
