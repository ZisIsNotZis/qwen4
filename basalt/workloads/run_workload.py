#!/usr/bin/env python3
"""Run a selected workload group against one temporary Basalt server and record raw measurements."""
import argparse, json, subprocess, time, re, statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import HTTPError

ap = argparse.ArgumentParser()
ap.add_argument("--pack", type=Path, required=True)
ap.add_argument("--flags", default="")
ap.add_argument("--workload", type=Path, required=True)
ap.add_argument("--family", required=True, help="comma-separated families")
ap.add_argument("--count", type=int, default=8)
ap.add_argument("--concurrency", default="1", help="comma-separated concurrency values")
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--label", required=True)
ap.add_argument("--port", type=int, default=8082)
ap.add_argument("--out", type=Path, default=Path(r"D:\basalt\p2\results"))
ap.add_argument("--model", default=None)
ap.add_argument("--max-tokens", type=int, default=None)
ap.add_argument("--warm-repeat", action="store_true", help="repeat same tasks once with sessions to measure warm prefix")
ap.add_argument("--warm-max-tokens", type=int, default=None)
ap.add_argument("--keep-cache", action="store_true", help="do not clear conversation cache before each wave")
ap.add_argument("--no-session", action="store_true", help="omit session_id")
ap.add_argument("--warm-new-session", action="store_true", help="use fresh session id on warm wave")
ap.add_argument("--warm-followup", action="store_true", help="append assistant OK + follow-up user on warm wave")
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--top-p", type=float, default=None)
ap.add_argument("--top-k", type=int, default=None)
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--thinking", choices=["off", "on", "default"], default="off", help="enable_thinking value; default omits the field")
ap.add_argument("--reasoning-effort", default=None)
ap.add_argument("--reasoning-budget", type=int, default=None)
ap.add_argument("--conc-counts", default="", help="per-concurrency task count, e.g. 1=4,8=8; overrides --count per concurrency")
a = ap.parse_args()
CONC_COUNTS = {}
for part in str(a.conc_counts).split(","):
    if "=" in part:
        k, v = part.split("=", 1); CONC_COUNTS[int(k)] = int(v)
def conc_count(conc):
    return CONC_COUNTS.get(conc, a.count)
ROOT = Path(r"D:\basalt")
opener = build_opener(ProxyHandler({}))

def req(path, body=None, timeout=1200):
    data = json.dumps(body).encode() if body is not None else None
    r = Request(f"http://127.0.0.1:{a.port}{path}", data, {"Content-Type": "application/json"})
    with opener.open(r, timeout=timeout) as resp:
        return json.load(resp)

def clear_cache():
    try:
        req("/v1/cache/clear", {}, timeout=60)
    except Exception as e:
        print("cache clear failed", e, flush=True)

def chat(task, max_tokens, session, timeout=1800):
    body = {"messages": task["messages"], "max_tokens": max_tokens,
            "temperature": a.temperature}
    if a.thinking == "on":
        body["enable_thinking"] = True
    elif a.thinking == "off":
        body["enable_thinking"] = False
    if a.reasoning_effort is not None:
        body["reasoning_effort"] = a.reasoning_effort
    if a.reasoning_budget is not None:
        body["reasoning_budget_tokens"] = a.reasoning_budget
    if a.top_p is not None:
        body["top_p"] = a.top_p
    if a.top_k is not None:
        body["top_k"] = a.top_k
    if a.seed is not None:
        body["seed"] = a.seed
    if task.get("tools"):
        body["tools"] = task["tools"]
    if a.model:
        body["model"] = a.model
    if session:
        body["session_id"] = session
    t0 = time.monotonic()
    try:
        r = req("/v1/chat/completions", body, timeout=timeout)
        wall = time.monotonic() - t0
        t = r.get("timings") or {}
        u = r.get("usage") or {}
        ch = r["choices"][0]
        msg = ch.get("message") or {}
        return {"ok": True, "id": task["id"], "family": task["family"], "wall": wall,
                "prompt_n": t.get("prompt_n", u.get("prompt_tokens", 0)),
                "cached_n": t.get("cache_n", 0),
                "prompt_ms": t.get("prompt_ms", 0.0),
                "decode_ms": t.get("predicted_ms", t.get("decode_ms", 0.0)),
                "decode_windows": t.get("decode_windows"),
                "decode_window_tokens": t.get("decode_window_tokens"),
                "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                "prefill_tps": t.get("prompt_per_second", 0.0),
                "decode_tps": t.get("predicted_per_second", 0.0),
                "gen_n": t.get("predicted_n", u.get("completion_tokens", 0)),
                "reasoning_n": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
                "finish": ch.get("finish_reason"),
                "tool_calls": len(msg.get("tool_calls") or []),
                "reasoning_chars": len(msg.get("reasoning_content") or ""),
                "content_chars": len(msg.get("content") or ""),
                "usage": u,
                "_text": {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or ""},
                "raw_id": r.get("id"), "timings": t}
    except Exception as e:
        wall = time.monotonic() - t0
        detail = ""
        if isinstance(e, HTTPError):
            detail = e.read(500).decode(errors="replace")
        return {"ok": False, "id": task["id"], "family": task["family"], "wall": wall,
                "error": str(e), "detail": detail}

def summarize_wave(rows, wall, metrics_before, metrics_after):
    ok = [x for x in rows if x["ok"]]
    err = [x for x in rows if not x["ok"]]
    def arr(k): return sorted(float(x.get(k) or 0) for x in ok)
    def med(k):
        v = arr(k)
        return statistics.median(v) if v else 0.0
    # newest metrics.requests correspond to this wave
    mr = (metrics_after or {}).get("requests") or []
    n = len(ok)
    recent = mr[:n] if n else []
    offered = sum(int(x.get("drafts_offered") or 0) for x in recent)
    accepted = sum(int(x.get("drafts_accepted") or 0) for x in recent)
    hit = [x.get("hit_rate") for x in recent if x.get("hit_rate") is not None]
    reason_tokens = [int(x.get("reasoning_n") or 0) for x in ok]
    gen_tokens = sum(x["gen_n"] for x in ok)
    reason_sum = sum(reason_tokens)
    return {
        "ok": n, "errors": len(err), "wall": wall,
        "agg_gen_tps": (gen_tokens / wall) if wall else 0.0,
        "gen_tokens": gen_tokens,
        "reasoning_tokens": reason_sum,
        "answer_tokens": gen_tokens - reason_sum,
        "reasoning_tokens_med": statistics.median(reason_tokens) if reason_tokens else 0,
        "reasoning_ratio": (reason_sum / gen_tokens) if gen_tokens else None,
        "tool_calls": sum(int(x.get("tool_calls") or 0) for x in ok),
        "finish_reasons": {str(x.get("finish")): sum(1 for y in ok if str(y.get("finish")) == str(x.get("finish"))) for x in ok},
        "prompt_tokens": sum(x["prompt_n"] for x in ok),
        "cached_tokens": sum(x["cached_n"] for x in ok),
        "ttft_med_ms": med("prompt_ms"), "ttft_p50_ms": med("prompt_ms"),
        "decode_tps_med": med("decode_tps"), "decode_tps_sum": sum(float(x.get("decode_tps") or 0) for x in ok),
        "client_wall_med": statistics.median([x["wall"] for x in ok]) if ok else 0.0,
        "queue_wait_med": statistics.median([max(0.0, x["wall"] - (x["prompt_ms"] + (x.get("decode_ms") or 0))/1000.0) for x in ok]) if ok else 0.0,
        "drafts_offered": offered, "drafts_accepted": accepted,
        "accept_rate": (accepted / offered) if offered else None,
        "draft_len_mean": (sum(int(x.get("output_tokens") or 0) for x in recent) / max(1, len(recent))) if recent else None,
        "hit_rate_mean": (sum(hit) / len(hit)) if hit else None,
        "conversation": (metrics_after or {}).get("conversation"),
        "rows": rows,
    }

def main():
    wl = json.loads(a.workload.read_text(encoding="utf-8"))
    families = [x for x in str(a.family).split(",") if x]
    concs = [int(x) for x in str(a.concurrency).split(",") if x]
    taskmap = {}
    for fam in families:
        ts = [t for t in wl["tasks"] if t.get("family") == fam]
        need = sum(conc_count(c) for c in concs) * a.repeats
        if len(ts) < need:
            raise SystemExit(f"need {need} tasks for family {fam}, have {len(ts)}")
        taskmap[fam] = ts[:need]
    outdir = a.out / a.label
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "server.log"
    flags = a.flags.split() + ["--host", "127.0.0.1", "--port", str(a.port)]
    res = {"label": a.label, "pack": str(a.pack), "flags": flags, "workload": str(a.workload),
           "workload_sha256": wl.get("sha256") or __import__("hashlib").sha256(a.workload.read_bytes()).hexdigest(), "workload_meta": {k: v for k, v in wl.items() if k != "tasks"},
           "families": families, "concurrencies": concs, "count": a.count,
           "sampling": {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k,
                        "seed": a.seed, "thinking": a.thinking, "reasoning_effort": a.reasoning_effort,
                        "reasoning_budget": a.reasoning_budget},
           "waves": []}
    t_boot = time.monotonic()
    with log_path.open("wb") as log:
        p = subprocess.Popen([str(ROOT / "bin" / "basalt.exe"), "serve", str(a.pack),
                              "--python", str(ROOT / "runtime" / "python.exe"), *flags],
                             cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 1200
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
            res["boot_s"] = time.monotonic() - t_boot
            for i in range(3):
                # No session_id: a named warm-up session would own a slot and skew later slot counts.
                chat({"id": f"warm{i}", "family": "warm", "messages": [{"role": "user", "content": f"Warm-up {i}. Reply with one short sentence."}]}, 16, None)
            clear_cache()
            status = req("/v1/status", timeout=30)
            res["status_after_load"] = status
            all_rows = []
            text_cache = {}
            for fam in families:
              tasks = taskmap[fam]
              cursor = 0
              for conc in concs:
                cnt = conc_count(conc)
                for rep in range(a.repeats):
                    run_tasks = tasks[cursor:cursor + cnt]
                    cursor += cnt
                    # one wave of selected tasks, split into chunks of concurrency
                    for start in range(0, cnt, conc):
                        wave_tasks = run_tasks[start:start + conc]
                        if not a.keep_cache:
                            clear_cache()
                        mb = req("/metrics", timeout=30)
                        t0 = time.monotonic()
                        with ThreadPoolExecutor(len(wave_tasks)) as ex:
                            futs = [ex.submit(chat, t, a.max_tokens or t.get("max_tokens", 512), None if a.no_session else (f"{a.label}-{t['session_key']}" if t.get('session_key') else f"{a.label}-{fam}-c{conc}-r{rep}-{t['id']}")) for t in wave_tasks]
                            rows = [f.result() for f in futs]
                        wall = time.monotonic() - t0
                        ma = req("/metrics", timeout=30)
                        for t, x in zip(wave_tasks, rows):
                            if x.get("ok"):
                                text_cache[(fam, t["id"])] = x.pop("_text", None)
                            else:
                                x.pop("_text", None)
                        sm = summarize_wave(rows, wall, mb, ma)
                        sm["wave_index"] = len(res["waves"])
                        sm["family"] = fam
                        sm["concurrency"] = conc
                        sm["repeat"] = rep
                        sm["task_ids"] = [t["id"] for t in wave_tasks]
                        res["waves"].append(sm)
                        (outdir / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
                        print(json.dumps({k: sm[k] for k in ["wave_index", "family", "concurrency", "repeat", "ok", "errors", "wall", "agg_gen_tps", "reasoning_tokens", "answer_tokens", "tool_calls", "ttft_med_ms", "decode_tps_med", "accept_rate", "hit_rate_mean", "cached_tokens"]}), flush=True)
                        all_rows.extend(rows)
                last_rep = a.repeats - 1
                if a.warm_repeat:
                    t0 = time.monotonic()
                    wt = a.warm_max_tokens or a.max_tokens or 512
                    def wtask(t):
                        if not a.warm_followup:
                            return t
                        nt = dict(t)
                        tx = text_cache.get((fam, t["id"])) or {}
                        ans = (tx.get("content") or "").strip() or "OK."
                        nt["messages"] = t["messages"] + [{"role": "assistant", "content": ans}, {"role": "user", "content": "Continue with the next step and state the final recommendation."}]
                        return nt
                    with ThreadPoolExecutor(min(conc, len(run_tasks))) as ex:
                        def wsess(t):
                            if a.no_session: return None
                            return (f"{a.label}-{t['session_key']}" if t.get('session_key') else f"{a.label}-{fam}-c{conc}-r{last_rep}-{t['id']}") + ("-warm" if a.warm_new_session else "")
                        futs = [ex.submit(chat, wtask(t), wt, wsess(t)) for t in run_tasks]
                        rows = [f.result() for f in futs]
                    wall = time.monotonic() - t0
                    sm = summarize_wave(rows, wall, None, req("/metrics", timeout=30))
                    sm["wave_index"] = "warm"; sm["family"] = fam; sm["concurrency"] = conc
                    sm["max_tokens"] = wt
                    res["waves"].append(sm)
                    (outdir / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
                    sm["warm"] = True
                    print(json.dumps({k: sm[k] for k in ["wave_index", "family", "concurrency", "ok", "errors", "wall", "agg_gen_tps", "reasoning_tokens", "answer_tokens", "decode_tps_med", "accept_rate", "hit_rate_mean", "cached_tokens"]}), flush=True)
            res["boot_status"] = status
            res["final_health"] = req("/health", timeout=10)
        finally:
            try:
                if p.poll() is None:
                    subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, timeout=30)
                    p.wait(timeout=30)
            except Exception:
                pass
            lines = []
            try:
                lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            except OSError:
                pass
            res["startup_lines"] = [x for x in lines if any(k in x for k in ["loaded", "kv ", "slots", "expert", "RAM floor", "swap:", "error"])][:80]
            res["done_lines"] = [x for x in lines if " done " in x][-200:]
            (outdir / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            print("WROTE", outdir / "result.json", flush=True)

if __name__ == "__main__":
    main()
