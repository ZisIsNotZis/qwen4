"""Scenario runner for a temporary Basalt server on this Windows box.

Same measurement definitions as the repo's bench.py:
  agg = sum(generated)/wall (client wall, includes prefill and queueing)
  per-stream = timings.predicted_per_second (server decode, no queueing)
  TTFT = timings.prompt_ms
"""
import argparse
import re
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

ap = argparse.ArgumentParser()
ap.add_argument("--pack", type=Path, required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--flags", default="")
ap.add_argument("--scen", default="short1,short8,p1,p4,p8,p16,p32")
ap.add_argument("--out", type=Path, default=Path(r"D:\basalt\p2\results"))
ap.add_argument("--port", type=int, default=8082)
ap.add_argument("--prompts", type=Path, default=Path(r"D:\basalt\prompts.json"))
ap.add_argument("--boot-timeout", type=int, default=900)
ap.add_argument("--existing", action="store_true", help="Use the running desktop boot service without stopping it")
ap.add_argument("--gen", type=int, default=128)
ap.add_argument("--model", default="m")
a = ap.parse_args()

ROOT = Path(r"D:\basalt")
opener = build_opener(ProxyHandler({}))
if a.existing:
    boot = (ROOT / "start-at-boot.cmd").read_text()
    key = re.search(r"--api-key\s+(\S+)", boot).group(1)

P = json.loads(a.prompts.read_text(encoding="utf-8"))
LONG = [x["text"] for x in P["prompts"]]
SHORT = [x["text"] for x in P["short"]]
FOLLOW = "\n\nObservation: the test run failed with exit code 1.\n\nTask: explain the failure in one paragraph and patch it."


def req(path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    r = Request(f"http://127.0.0.1:{a.port}{path}", data, {"Content-Type": "application/json"})
    if a.existing:
        r.add_unredirected_header("Authorization", "Bearer " + key)
    with opener.open(r, timeout=timeout) as resp:
        return json.load(resp)


def chat(messages, session=None, gen=None, prompt_completion=False):
    t0 = time.monotonic()
    body = {"model": a.model, "messages": messages, "max_tokens": gen or a.gen,
            "temperature": 0.0, "enable_thinking": False}
    if session:
        body["session_id"] = session
    r = req("/v1/chat/completions", body)
    wall = time.monotonic() - t0
    t = r.get("timings") or {}
    txt = ""
    try:
        txt = r["choices"][0]["message"]["content"] or ""
    except Exception:
        pass
    return {"text": txt, "wall": round(wall, 3), "prompt_n": t.get("prompt_n", 0),
            "cache_n": t.get("cache_n", 0), "ttft_ms": round(t.get("prompt_ms") or 0, 1),
            "prefill_tps": round(t.get("prompt_per_second") or 0, 1),
            "gen_n": t.get("predicted_n", 0),
            "decode_tps": round(t.get("predicted_per_second") or 0, 1),
            "finish": r["choices"][0].get("finish_reason")}


def wave(items, session_prefix=None):
    """items: list of (prompt, gen) tuples, all fired at once."""
    t0 = time.monotonic()
    with ThreadPoolExecutor(len(items)) as ex:
        futs = [ex.submit(chat, [{"role": "user", "content": p}], 
                          (f"{session_prefix}{k}" if session_prefix else None), g)
                for k, (p, g) in enumerate(items)]
        out = [f.result() for f in futs]
    wall = time.monotonic() - t0
    return out, wall


def row(tag, out, wall, **kw):
    dec = sorted(r["decode_tps"] for r in out)
    d = {"scenario": tag, "n": len(out), "wall": round(wall, 2),
         "agg_tps": round(sum(r["gen_n"] for r in out) / wall, 2) if wall else 0,
         "prompt_tokens": sum(r["prompt_n"] for r in out),
         "cached_tokens": sum(r["cache_n"] for r in out),
         "ttft_ms": [round(r["ttft_ms"], 1) for r in out],
         "decode_median": round(dec[len(dec) // 2], 1) if dec else 0,
         "decode_min": round(dec[0], 1) if dec else 0,
         "decode_sum": round(sum(dec), 1),
         "reqs": out}
    d.update(kw)
    return d


def run_scens(names):
    rows, convs = [], {}
    for name in names:
        if name.startswith("short"):
            n = int(name[5:])
            out, wall = wave([(SHORT[i], 256) for i in range(n)])
            rows.append(row(name, out, wall))
        elif name == "solo32":              # one cold 32K prompt distinct from p8
            out, wall = wave([(LONG[8], a.gen)])
            rows.append(row(name, out, wall))
        elif name.startswith("p"):          # cold 32K, N distinct prompts
            n = int(name[1:])
            out, wall = wave([(LONG[i], a.gen) for i in range(n)])
            rows.append(row(name, out, wall))
        elif name.startswith("hot"):        # same prompts again: prefix reuse
            n = int(name[3:])
            out, wall = wave([(LONG[i], a.gen) for i in range(n)])
            rows.append(row(name, out, wall))
        elif name.startswith("conv"):       # two agent turns with session affinity
            n = int(name[4:])
            if n not in convs:
                convs[n] = [[{"role": "user", "content": LONG[i]}] for i in range(n)]
            cs = convs[n]
            for turn in (1, 2):
                t0 = time.monotonic()
                with ThreadPoolExecutor(n) as ex:
                    futs = [ex.submit(chat, cs[k], f"agent{k}") for k in range(n)]
                    out = [f.result() for f in futs]
                wall = time.monotonic() - t0
                rows.append(row(f"{name}_t{turn}", out, wall))
                for k in range(n):
                    cs[k] = cs[k] + [{"role": "assistant", "content": out[k]["text"]},
                                     {"role": "user", "content": FOLLOW}]
        elif name.startswith("inj"):        # N x 32K resident + one 128K cold prefill
            n = int(name[3:])
            items = [(LONG[i], a.gen) for i in range(n)]
            items.append(("\n\n".join(LONG[0:4]), 64))
            out, wall = wave(items)
            rows.append(row(name, out, wall))
        else:
            raise SystemExit("unknown scenario " + name)
        try:
            rows[-1]["metrics"] = req("/metrics", timeout=15)
        except Exception as e:
            rows[-1]["metrics_error"] = str(e)
        print(name, rows[-1]["wall"], rows[-1]["agg_tps"], rows[-1]["decode_median"], flush=True)
    return rows


def engine_lines(log_path, patterns):
    keep = []
    try:
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if any(p in line for p in patterns):
                keep.append(line.strip())
    except OSError:
        pass
    return keep[-400:]


def probe(names, res, path):
    """probe<count>x<clients>x<output limit>. Change suffix, or use turns for append-only chat."""
    from urllib.error import HTTPError
    histories = {}
    for turn, name in enumerate(names):
        count, clients, limit = map(int, name[5:].split("x"))

        def one(i):
            start = time.monotonic()
            prompt = f"Workspace {i}.\n{LONG[i % len(LONG)]}\nReview {turn}. Explain the implementation in detail."
            try:
                messages = histories.get(i, [{"role": "user", "content": prompt}])
                if name.startswith("mixed"):
                    cap = limit if i % 2 == 0 else 1
                    r = chat(messages, f"workspace{i}", cap)
                    r["limit"] = cap
                    messages.extend([{"role": "assistant", "content": r.pop("text")},
                                     {"role": "user", "content": FOLLOW}])
                elif name.startswith("turn"):
                    r = chat(messages, f"workspace{i}", limit)
                    messages.extend([{"role": "assistant", "content": r.pop("text")},
                                     {"role": "user", "content": f"Step {turn+1}. Continue reviewing."}])
                else:
                    r = chat([{"role": "user", "content": prompt}], f"workspace{i}", limit)
                    r.pop("text")
                histories[i] = messages
                return r
            except Exception as e:
                return {"index": i, "error": str(e), "detail": e.read(400).decode(errors="replace") if isinstance(e, HTTPError) else "",
                        "wall": time.monotonic() - start}

        start = time.monotonic()
        with ThreadPoolExecutor(clients) as pool:
            out = list(pool.map(one, range(count)))
        wall = time.monotonic() - start
        ok = [r for r in out if "error" not in r]
        errors = [r for r in out if "error" in r]
        data = row(name, ok, wall, errors=errors, rps=len(ok)/wall)
        try:
            data["conversation"] = req("/metrics", timeout=10).get("conversation")
        except OSError:
            pass
        res["rows"].append(data)
        path.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(name, len(ok), data["wall"], data["agg_tps"], data["cached_tokens"], data["prompt_tokens"], errors[:1], flush=True)
        if errors:
            raise RuntimeError("probe request failed")


def main():
    a.out.mkdir(parents=True, exist_ok=True)
    d = a.out / a.label
    d.mkdir(parents=True, exist_ok=True)
    flags = a.flags.split() + ["--host", "127.0.0.1", "--port", str(a.port)]
    res = {"label": a.label, "pack": str(a.pack), "pack_bytes": a.pack.stat().st_size,
           "flags": flags, "scen": a.scen, "gen": a.gen, "rows": []}
    log_path = d / "server.log"
    if a.existing:
        res["model"] = a.model
        for i in range(3):
            chat([{"role": "user", "content": f"Warm {i}. List 20 ways to test a parser."}], f"warm{i}")
        names = [s for s in a.scen.split(",") if s]
        if names[0].startswith(("probe", "turns", "mixed")):
            probe(names, res, d / "result.json")
        else:
            res["rows"] = run_scens(names)
            (d / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        return
    t_boot = time.monotonic()
    with log_path.open("wb") as log:
        p = subprocess.Popen([str(ROOT / "bin" / "basalt.exe"), "serve", str(a.pack),
                              "--python", str(ROOT / "runtime" / "python.exe"), *flags],
                             cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + a.boot_timeout
            while True:
                if p.poll() is not None:
                    raise RuntimeError("server exited; see " + str(log_path))
                try:
                    if req("/health", timeout=2).get("loaded"):
                        break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise RuntimeError("boot timeout")
                time.sleep(2)
            res["boot_seconds"] = round(time.monotonic() - t_boot, 1)
            print("READY in", res["boot_seconds"], flush=True)
            res["startup"] = engine_lines(log_path, ["elastic", "expert", "kv ", "RAM floor",
                                                     "slots", "placed", "INFO slot", "drafter",
                                                     "quant=", "READY"])
            try:
                res["status"] = req("/v1/status", timeout=20)
            except Exception as e:
                res["status"] = {"error": str(e)}
            for i in range(3):
                chat([{"role": "user", "content": f"Warm {i}. List 20 ways to test a parser."}],
                     f"warm{i}")
            if a.scen.startswith(("probe", "turns", "mixed")):
                probe(a.scen.split(","), res, d / "result.json")
            else:
                res["rows"] = run_scens([s for s in a.scen.split(",") if s])
        finally:
            try:
                if p.poll() is None:
                    subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"],
                                   capture_output=True, timeout=30)
                    p.wait(timeout=30)
            except Exception:
                pass
            res["done_lines"] = engine_lines(log_path, ["hit=", "done "])
            (d / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            print("WROTE", d / "result.json", flush=True)


main()
