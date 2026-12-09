#!/usr/bin/env python3
"""Concurrent inference benchmark for the Qwen4 llama-server service.

Starts a server with a given config, warms it up, runs a scenario
(1..16 concurrent 32K-token streams, shared prefixes, resume, ...) and
records per-stream and aggregate measurements plus system telemetry.

Usage:
  python3 bench.py --config base32 --scenarios c1_32k,c4_32k
  python3 bench.py --config svc64  --scenarios all
  python3 bench.py --config svc64  --attach            # use running server
(configs: base32, svc64, svc, svc_nc, svc_mtp, svc_ngram, svc_off6, p16_q4, ...; see CONFIGS)
"""
import argparse
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts.json"
RESULTS = HERE / "results"
LOGS = HERE / "logs"

MODEL = os.environ.get(
    "MODEL",
    "/home/z/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
    "snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ3_XXS/"
    "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf")
BIN = "/home/z/llama.cpp/build/bin/llama-server"

# ---------------------------------------------------------------- configs

BASE_ARGS = [
    "-m", MODEL, "-ngl", "999", "-cmoe", "--fit", "off",
    "--moe-cache-cpu-share", "0.0",
    "--host", "127.0.0.1",
    "--metrics", "--slots",
]

CONFIGS = {
    # single-stream reference: 32K slot, proven settings
    "base32": dict(args=["-c", "32768", "-ctk", "q8_0", "-ctv", "q8_0",
                         "--moe-cache-mib", "8192", "-t", "2", "-np", "1"]),
    # 8 slots x 32K occupied, unified pool
    "p8_q8": dict(args=["-c", "262144", "-ctk", "q8_0", "-ctv", "q8_0",
                        "--moe-cache-mib", "6144", "-t", "4", "-np", "8",
                        "--cache-ram", "4096", "--ctx-checkpoints", "8",
                        "--cache-idle-slots"]),
    "p8_q4": dict(args=["-c", "262144", "-ctk", "q4_0", "-ctv", "q4_0",
                        "--moe-cache-mib", "7680", "-t", "4", "-np", "8",
                        "--cache-ram", "4096", "--ctx-checkpoints", "8",
                        "--cache-idle-slots"]),
    # isolate cache-restore defect: no RAM cache / no idle eviction
    "p1_nocache": dict(args=["-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0",
                             "--moe-cache-mib", "8192", "-t", "4", "-np", "1"]),
    "p4_nocache": dict(args=["-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0",
                             "--moe-cache-mib", "8192", "-t", "4", "-np", "4",
                             "--ctx-checkpoints", "8"]),
    # multi-slot resident (no RAM cache): 8 slots x 32K q8 fits exactly in 256K pool
    "p8_noRAM": dict(args=["-c", "262144", "-ctk", "q8_0", "-ctv", "q8_0",
                           "--moe-cache-mib", "6144", "-t", "4", "-np", "8",
                           "--ctx-checkpoints", "8"]),
    # DFlash2 block drafter (the pack's own RadixArk drafter, converted to GGUF).  The 791 MiB
    # draft model takes VRAM, so the expert cache drops by the same 800 MiB: the comparison is
    # "same VRAM, with/without the drafter", not "same expert cache".
    "p8_q4_dfl2": dict(args=["-c", "262144", "-ctk", "q4_0", "-ctv", "q4_0",
                             "--moe-cache-mib", "6880", "-t", "4", "-np", "8",
                             "--cache-ram", "4096", "--ctx-checkpoints", "8",
                             "-md", "/home/z/qwen4/llama.cpp/models/DFlash2-qwen4.gguf",
                             "--spec-type", "draft-dflash2", "-fa", "on"]),
    # one slot x 128K: the shape the other engines use for c1_128k
    "p1_128k": dict(args=["-c", "131072", "-ctk", "q4_0", "-ctv", "q4_0",
                          "--moe-cache-mib", "9000", "-t", "4", "-np", "1"]),
    # 8 slots x 64K (the shape the other engines use for the same 512K-token load)
    "p8_q4_64k": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                            "--moe-cache-mib", "5200", "-t", "4", "-np", "8",
                            "--cache-ram", "4096", "--ctx-checkpoints", "8"]),
    # control for p8_q4_dfl2: same VRAM and -fa on, no drafter, so the slowdown can be attributed
    "p8_q4_fa": dict(args=["-c", "262144", "-ctk", "q4_0", "-ctv", "q4_0",
                           "--moe-cache-mib", "6880", "-t", "4", "-np", "8",
                           "--cache-ram", "4096", "--ctx-checkpoints", "8", "-fa", "on"]),
    # 16 slots x 32K q4 = 512K pool
    "p16_q4": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                         "--moe-cache-mib", "6400", "-t", "4", "-np", "16",
                         "--ctx-checkpoints", "4"]),
    # interference probes: 2 slots x 32K, vary expert residency / CPU share / ubatch
    "thr_q4_big": dict(args=["-c", "65536", "-ctk", "q4_0", "-ctv", "q4_0",
                             "--moe-cache-mib", "11200", "-t", "4", "-np", "2"]),
    "thr_q8_cpu": dict(args=["-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
                             "--moe-cache-mib", "8192", "--moe-cache-cpu-share", "0.4",
                             "-t", "12", "-np", "2"]),
    "thr_q8_ub128": dict(args=["-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
                               "--moe-cache-mib", "8192", "-ub", "128", "-t", "4", "-np", "2"]),
    "thr_ub2048": dict(args=["-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
                              "--moe-cache-mib", "8192", "-ub", "2048", "-b", "4096",
                              "-t", "4", "-np", "2"]),
    "thr_b512": dict(args=["-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
                           "--moe-cache-mib", "8192", "-b", "512", "-ub", "512",
                           "-t", "4", "-np", "2"]),
    "thr_nocb": dict(args=["-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0",
                           "--moe-cache-mib", "8192", "-nocb", "-t", "4", "-np", "2"]),
    "p4_ub4k": dict(args=["-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0",
                          "--moe-cache-mib", "8192", "-ub", "4096", "-b", "8192",
                          "-t", "4", "-np", "4"]),
    "p8_ub4k_q4": dict(args=["-c", "262144", "-ctk", "q4_0", "-ctv", "q4_0",
                             "--moe-cache-mib", "6400", "-ub", "4096", "-b", "8192",
                             "-t", "4", "-np", "8"]),
    # 16-slot adaptive service: unified 512K pool (=16 x 32K), 64K per-stream cap
    "svc16_q4": dict(args=["-c", "524288", "-kvu", "--kv-unified-per-slot", "65536",
                           "-ctk", "q4_0", "-ctv", "q4_0", "--moe-cache-mib", "6000",
                           "-ub", "4096", "-b", "8192", "-t", "4", "-np", "16",
                           "--ctx-checkpoints", "4"]),
    # unified 16-slot service candidates (12 x 32K pool vs 16 x 32K pool)
    "svcA16": dict(args=["-c", "393216", "-kvu", "--kv-unified-per-slot", "65536",
                         "-ctk", "q4_0", "-ctv", "q4_0", "--moe-cache-mib", "7200",
                         "-ub", "1024", "-b", "2048", "-t", "4", "-np", "16",
                         "--ctx-checkpoints", "4", "--cache-ram", "2048"]),
    "svcB16": dict(args=["-c", "524288", "-kvu", "--kv-unified-per-slot", "65536",
                         "-ctk", "q4_0", "-ctv", "q4_0", "--moe-cache-mib", "6000",
                         "-ub", "1024", "-b", "2048", "-t", "4", "-np", "16",
                         "--ctx-checkpoints", "4", "--cache-ram", "2048"]),
    "svcC16": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                         "--moe-cache-mib", "6000", "-ub", "1024", "-b", "2048",
                         "-t", "4", "-np", "16", "--ctx-checkpoints", "4"]),
    "svcD8": dict(args=["-c", "262144", "-ctk", "q4_0", "-ctv", "q4_0",
                        "--moe-cache-mib", "7000", "-ub", "2048", "-b", "4096",
                        "-t", "4", "-np", "8", "--ctx-checkpoints", "4"]),
    "svcC16b": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                          "--moe-cache-mib", "6000", "-ub", "2048", "-b", "4096",
                          "-t", "4", "-np", "16", "--ctx-checkpoints", "4"]),
    "svcU8": dict(args=["-c", "262144", "-kvu", "--kv-unified-per-slot", "65536",
                        "-ctk", "q4_0", "-ctv", "q4_0", "--moe-cache-mib", "7800",
                        "-ub", "2048", "-b", "4096", "-t", "4", "-np", "8",
                        "--ctx-checkpoints", "4"]),
    "ncm6": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                       "--moe-cache-mib", "6000", "-ub", "2048", "-b", "4096",
                       "-t", "8", "-np", "16", "--n-cpu-moe", "6"]),
    "ncm10": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                        "--moe-cache-mib", "6000", "-ub", "2048", "-b", "4096",
                        "-t", "8", "-np", "16", "--n-cpu-moe", "10"]),
    # FINAL service default: 16 slots x 32K, q4 KV, 6GB expert cache
    "svc": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                      "--moe-cache-mib", "6000", "-ub", "2048", "-b", "4096",
                      "-t", "4", "-np", "16", "--ctx-checkpoints", "4"]),
    # 6 expert-FFN layers pinned to CPU RAM (~2.6 GB VRAM freed for the GPU expert cache),
    # probe for the 16-stream expert-thrash cliff
    "svc_off6": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                           "--moe-cache-mib", "8600", "-ub", "2048", "-b", "4096",
                           "-t", "8", "-np", "16", "--ctx-checkpoints", "4",
                           "-ncmoe", "6"]),
    # speculative decoding probes on the coding corpus (MTP block = +VRAM, so less expert cache)
    "svc_mtp": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                          "--moe-cache-mib", "5500", "-ub", "2048", "-b", "4096",
                          "-t", "4", "-np", "16", "--ctx-checkpoints", "4",
                          "--spec-type", "draft-mtp"]),
    "svc_ngram": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                            "--moe-cache-mib", "6000", "-ub", "2048", "-b", "4096",
                            "-t", "4", "-np", "16", "--ctx-checkpoints", "4",
                            "--spec-type", "ngram-simple"]),
    # same as svc but WITHOUT cache-ram / ctx-checkpoints / idle-slot eviction
    "svc_nc": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                         "--moe-cache-mib", "6000", "-ub", "2048", "-b", "4096",
                         "-t", "4", "-np", "16"]),
    # long-context variant: 8 slots x 64K
    "svc64": dict(args=["-c", "524288", "-ctk", "q4_0", "-ctv", "q4_0",
                        "--moe-cache-mib", "6500", "-ub", "2048", "-b", "4096",
                        "-t", "4", "-np", "8", "--ctx-checkpoints", "4",
                        "--cache-ram", "2048", "--cache-idle-slots"]),
    # expert-cache scaling probes at short context (8 slots)
    "e10_short": dict(args=["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
                            "--moe-cache-mib", "10240", "-t", "4", "-np", "8"]),
    "e11_short": dict(args=["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
                            "--moe-cache-mib", "11500", "-t", "4", "-np", "8"]),
    "e6_short": dict(args=["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
                           "--moe-cache-mib", "6144", "-t", "4", "-np", "8"]),
    # adaptive 16-slot service, unified pool, per-slot cap 64K
    "svc16_q8": dict(args=["-c", "524288", "--kv-unified-per-slot", "65536",
                           "-ctk", "q8_0", "-ctv", "q8_0",
                           "--moe-cache-mib", "4096", "-t", "4", "-np", "16",
                           "--cache-ram", "4096", "--ctx-checkpoints", "8",
                           "--cache-idle-slots"]),
    "svc8_q8": dict(args=["-c", "262144", "--kv-unified-per-slot", "65536",
                          "-ctk", "q8_0", "-ctv", "q8_0",
                          "--moe-cache-mib", "6144", "-t", "4", "-np", "8",
                          "--cache-ram", "4096", "--ctx-checkpoints", "8",
                          "--cache-idle-slots"]),
}

# ---------------------------------------------------------------- telemetry


def read_kv(path):
    d = {}
    for line in Path(path).read_text().splitlines():
        p = line.replace(":", "").split()
        if len(p) >= 2:
            try:
                d[p[0]] = int(p[1])
            except ValueError:
                pass
    return d


def disk_bytes(dev="sdd"):
    for line in Path("/proc/diskstats").read_text().splitlines():
        f = line.split()
        if f[2] == dev:
            return int(f[5]) * 512, int(f[9]) * 512
    return 0, 0


def gpu_sample():
    try:
        s = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw,"
             "clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=3)
        return [float(x) for x in s.splitlines()[0].split(",")]
    except Exception:
        return [float("nan")] * 5


class Telemetry(threading.Thread):
    def __init__(self, port):
        super().__init__(daemon=True)
        self.port = port
        self.stop_ev = threading.Event()
        self.samples = []
        self.metrics = []
        self.prev = None

    def run(self):
        while not self.stop_ev.is_set():
            now = time.monotonic()
            mem = read_kv("/proc/meminfo")
            vm = read_kv("/proc/vmstat")
            cpu = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
            dr, dw = disk_bytes()
            g = gpu_sample()
            s = {"t": now, "gpu_mem": g[0], "gpu_util": g[1], "gpu_w": g[2],
                 "mem_avail": mem["MemAvailable"] / 1048576,
                 "swap_used": (mem["SwapTotal"] - mem["SwapFree"]) / 1048576,
                 "si": vm.get("pswpin", 0), "so": vm.get("pswpout", 0),
                 "faults": vm.get("pgmajfault", 0), "disk_r": dr, "disk_w": dw,
                 "cpu": cpu}
            if self.prev:
                p = self.prev
                dt = now - p["t"]
                tot = sum(cpu[:8]) - sum(p["cpu"][:8])
                idle = (cpu[3] + cpu[4]) - (p["cpu"][3] + p["cpu"][4])
                s["cpu_pct"] = 100.0 * (1 - idle / tot) if tot > 0 else 0.0
                s["iowait_pct"] = 100.0 * (cpu[4] - p["cpu"][4]) / tot if tot > 0 else 0.0
                s["disk_r_mbs"] = (dr - p["disk_r"]) / dt / 1e6
                s["faults_s"] = (s["faults"] - p["faults"]) / dt
            else:
                s.update(cpu_pct=0.0, iowait_pct=0.0, disk_r_mbs=0.0, faults_s=0.0)
            self.prev = s
            self.samples.append(s)
            try:
                m = urllib.request.urlopen(f"http://127.0.0.1:{self.port}/metrics",
                                           timeout=2).read().decode()
                kv = {}
                for line in m.splitlines():
                    if line.startswith("#"):
                        continue
                    mo = re.match(r"llamacpp:(\w+)(\{[^}]*\})?\s+([\d.e+-]+)", line)
                    if mo:
                        kv[mo.group(1)] = float(mo.group(3))
                kv["t"] = now
                self.metrics.append(kv)
            except Exception:
                pass
            self.stop_ev.wait(1.0)

    def summary(self):
        def avg(k):
            v = [s[k] for s in self.samples if s.get(k) == s.get(k)]
            return round(statistics.mean(v), 2) if v else None
        return {
            "gpu_mem_max": max((s["gpu_mem"] for s in self.samples), default=None),
            "gpu_util_avg": avg("gpu_util"), "gpu_w_avg": avg("gpu_w"),
            "cpu_pct_avg": avg("cpu_pct"), "iowait_avg": avg("iowait_pct"),
            "mem_avail_min": round(min(s["mem_avail"] for s in self.samples), 2) if self.samples else None,
            "swap_max": round(max(s["swap_used"] for s in self.samples), 2) if self.samples else None,
            "disk_r_mbs_avg": avg("disk_r_mbs"),
            "faults_s_avg": round(avg("faults_s") or 0, 1),
            "kv_usage_max": round(max((m.get("kv_cache_usage_ratio", 0) for m in self.metrics), default=0), 3),
        }


# ---------------------------------------------------------------- requests


def sse_request(port, body, timeout=3600):
    """Streamed completion request -> per-request timeline."""
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft = None
    n_chunks = 0
    times = []
    text = []
    timings = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            if d.get("content"):
                n_chunks += 1
                times.append(round(time.monotonic() - t0, 3))
                if ttft is None:
                    ttft = time.monotonic() - t0
                text.append(d["content"])
            if "timings" in d:
                timings = d["timings"]
    end = time.monotonic()
    timings = timings or {}
    return {
        "wall": round(end - t0, 3),
        "ttft": round(ttft, 3) if ttft else None,
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "prompt_tps": timings.get("prompt_per_second"),
        "pred_n": timings.get("predicted_n"),
        "pred_ms": timings.get("predicted_ms"),
        "pred_tps": timings.get("predicted_per_second"),
        "chunks": n_chunks,
        "chars": sum(len(x) for x in text),
        "head": "".join(text)[:120].replace("\n", " "),
        "times": times,
    }


def run_concurrent(port, prompts, gen, stagger=0.0):
    """Launch one request per prompt, staggered, return results in order."""
    out = [None] * len(prompts)
    threads = []

    def work(i, p):
        if stagger:
            time.sleep(i * stagger)
        try:
            out[i] = sse_request(port, {
                "prompt": p, "n_predict": gen, "temperature": 0.0,
                "ignore_eos": True, "cache_prompt": True, "stream": True,
            })
        except Exception as e:  # noqa: BLE001
            out[i] = {"error": repr(e)}

    t0 = time.monotonic()
    for i, p in enumerate(prompts):
        th = threading.Thread(target=work, args=(i, p), daemon=True)
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    wall = time.monotonic() - t0
    return out, round(wall, 2)


def aggregate(results, wall):
    ok = [r for r in results if r and "error" not in r and r.get("pred_n")]
    if not ok:
        return {"streams_ok": 0, "wall": wall}
    tot_pred = sum(r["pred_n"] for r in ok)
    tot_pref = sum(r["prompt_n"] for r in ok)
    return {
        "streams": len(results), "streams_ok": len(ok), "wall_s": wall,
        "agg_tps": round(tot_pred / wall, 2),
        "sum_pred_tps": round(sum(r["pred_tps"] or 0 for r in ok), 2),
        "tps_mean": round(statistics.mean(r["pred_tps"] for r in ok), 2),
        "tps_min": round(min(r["pred_tps"] for r in ok), 2),
        "tps_max": round(max(r["pred_tps"] for r in ok), 2),
        "ttft_mean": round(statistics.mean(r["ttft"] for r in ok if r["ttft"]), 2),
        "ttft_max": round(max(r["ttft"] for r in ok if r["ttft"]), 2),
        "prefill_tokens": tot_pref,
        "prefill_tps_agg": round(tot_pref / max(1e-9, sum((r["prompt_ms"] or 0) / 1000 for r in ok) / len(ok)), 1),
        "gen_tokens": tot_pred,
    }


# ---------------------------------------------------------------- server

def start_server(name, cfg, port=8080):
    LOGS.mkdir(exist_ok=True)
    # make sure no stale server owns the port (a killed/restarting llama-server can
    # linger for many seconds and then answer 503 to every request)
    subprocess.run(["pkill", "-x", "llama-server"], check=False)
    for _ in range(60):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            time.sleep(0.5)
        except OSError:
            break
    logf = LOGS / f"{name}.log"
    args = [BIN] + BASE_ARGS + ["--port", str(port)] + cfg["args"]
    log = open(logf, "w")
    log.write(" ".join(args) + "\n")
    log.flush()
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 300:
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read().decode()
            if '"ok"' in r:
                return p, log, round(time.monotonic() - t0, 1), args
        except Exception:
            pass
        if p.poll() is not None:
            raise RuntimeError(f"server died, see {logf}")
        time.sleep(1.0)
    raise RuntimeError("server did not become healthy")


def stop_server(p, log):
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        p.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
    log.close()
    time.sleep(2)


# ---------------------------------------------------------------- scenarios

def load_prompts():
    return json.loads(PROMPTS.read_text())


def scenarios_for(names, data, ctx, gen):
    """Map scenario name -> list of prompts + gen + stagger + meta."""
    long_p = [p["text"] for p in data["prompts"] if p["tokens"] >= 30000]
    short_p = [p["text"] for p in data["short"]]
    all_sc = {}

    def add(name, prompts, g, stagger=0.0, meta=None):
        all_sc[name] = dict(prompts=prompts, gen=g, stagger=stagger, meta=meta or {})

    # disjoint prompt slices per concurrency level -> every scenario starts cold
    slices = {1: (0, 1), 2: (1, 3), 4: (3, 7), 8: (7, 15), 16: (15, 31)}
    for n, (a, b) in slices.items():
        add(f"c{n}_32k", long_p[a:b], gen)
    add("c16_short", short_p[:16], 256)
    add("c1_short", short_p[:1], 256)
    add("c2_short", short_p[:2], 256)
    add("c4_short", short_p[:4], 256)
    add("c8_short", short_p[:8], 256)
    add("c1_64k", [p["text"] for p in data["long64"][:1]], 64)
    # 8 distinct 60K prompts: only long64 has 3, so pair neighbours like the other tracks do
    # two 32K prompts per slot = ~64K, the same construction the other tracks use
    add("c1_128k", [long_p[0] + "\n\n" + long_p[1] + "\n\n" + long_p[2] + "\n\n" + long_p[3]], 64)
    add("c8_64k_x", [long_p[2 * i] + "\n\n" + long_p[2 * i + 1] for i in range(8)], 64)

    sh = data["shared"]
    add("shared4", [sh["prefix"] + s["text"] for s in sh["suffixes"][:4]], gen, stagger=0.5,
        meta={"prefix_tokens": sh["prefix_tokens"]})
    add("shared4_cold", [sh["prefix"] + s["text"] for s in sh["suffixes"][4:8]], gen, stagger=0.5,
        meta={"prefix_tokens": sh["prefix_tokens"]})

    # resume: same prompt twice, second after idle -> prefix cache / state restore
    resume_p = long_p[0]
    all_sc["resume"] = dict(prompts=[resume_p], gen=64, stagger=0.0,
                            meta={"repeat": 2, "idle": 3.0})
    # extend: turn 2 appends an incremental 40-token observation to the same 32K conversation
    ext = resume_p + "\n\nObservation: build failed with exit code 1.\n\nTask: diagnose and patch."
    all_sc["extend"] = dict(prompts=[resume_p, ext], gen=64, stagger=0.0,
                            meta={"note": "turn2 must prefetch only the new suffix"})

    if names == ["all"]:
        return all_sc
    out = {}
    for n in names:
        if n not in all_sc:
            raise SystemExit(f"unknown scenario {n}; have {sorted(all_sc)}")
        out[n] = all_sc[n]
    return out


def warmup(port, data, rounds=2):
    """Fill the expert cache with a long-ish generation before measuring."""
    p = data["short"][0]["text"]
    for _ in range(rounds):
        sse_request(port, {"prompt": p, "n_predict": 512, "temperature": 0.0,
                           "ignore_eos": True, "stream": True})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base32")
    ap.add_argument("--scenarios", default="c1_32k")
    ap.add_argument("--attach", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--tag", default="")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--no-warmup", action="store_true")
    a = ap.parse_args()

    data = load_prompts()
    names = [s for s in a.scenarios.split(",") if s]
    scs = scenarios_for(names, data, a.ctx, a.gen)
    RESULTS.mkdir(exist_ok=True)

    cfg = CONFIGS.get(a.config)
    if cfg is None and not a.attach:
        raise SystemExit(f"unknown config {a.config}; have {sorted(CONFIGS)}")

    name = a.config + (("_" + a.tag) if a.tag else "")
    load_s = None
    args = None
    if a.attach:
        proc = log = None
    else:
        print(f"[{name}] starting server ...", flush=True)
        proc, log, load_s, args = start_server(name, cfg, a.port)
        print(f"[{name}] healthy after {load_s}s", flush=True)

    tel = Telemetry(a.port)
    tel.start()
    try:
        if not a.no_warmup:
            t0 = time.monotonic()
            warmup(a.port, data)
            print(f"[{name}] warmup done in {time.monotonic()-t0:.1f}s", flush=True)
        for sname, sc in scs.items():
            if sc.get("meta", {}).get("repeat"):
                res = []
                for k in range(sc["meta"]["repeat"]):
                    r, w = run_concurrent(a.port, sc["prompts"], sc["gen"], sc["stagger"])
                    res.extend(r)
                    if k + 1 < sc["meta"]["repeat"]:
                        time.sleep(sc["meta"]["idle"])
                wall = sum(x["wall"] for x in res if x and "wall" in x)
            else:
                res, wall = run_concurrent(a.port, sc["prompts"], sc["gen"], sc["stagger"])
            agg = aggregate(res, wall) if not sc.get("meta", {}).get("repeat") else \
                {"wall_s": round(wall, 2),
                 "agg_tps": round(sum(r["pred_n"] for r in res if r and r.get("pred_n")) / wall, 2),
                 "per_request": res}
            agg.update({"config": name, "scenario": sname, "gen": sc["gen"],
                        "meta": sc.get("meta", {})})
            row = dict(agg)
            row["telemetry"] = tel.summary()
            row["load_s"] = load_s
            if args:
                row["argv"] = args
            (RESULTS / f"{name}__{sname}.json").write_text(json.dumps(
                {"agg": agg, "argv": args, "requests": res, "telemetry": tel.summary()}, indent=1))
            print(f"[{name}] {sname}: {json.dumps({k: agg[k] for k in agg if k in ('wall_s','agg_tps','tps_mean','tps_min','ttft_mean','ttft_max','prefill_tokens','prefill_tps_agg')})}", flush=True)
            if sc.get("meta", {}).get("repeat"):
                for i, r in enumerate(res):
                    print(f"    req{i}: prompt_n={r.get('prompt_n')} ttft={r.get('ttft')} "
                          f"prompt_tps={r.get('prompt_tps')} pred_tps={r.get('pred_tps')}")
    finally:
        tel.stop_ev.set()
        tel.join(timeout=3)
        if proc:
            stop_server(proc, log)
    print(json.dumps({"config": name, "telemetry": tel.summary()}))


if __name__ == "__main__":
    main()
