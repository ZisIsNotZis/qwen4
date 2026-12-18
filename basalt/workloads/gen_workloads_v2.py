#!/usr/bin/env python3
"""Deterministic workload generator for Basalt performance research (L1/L2).

Versioned by --version and --seed.  Context filler is deterministic; actual token
counts are recorded by the measurement runner per model tokenizer.
"""
import argparse, json, random, hashlib
from pathlib import Path

VERSION = "2"

FILLER_PARAS = [
    "The service reads a configuration file, validates each field, applies defaults for missing values, and records the resolved settings in its startup log.",
    "A worker thread drains the queue in arrival order, batches compatible requests, and releases each slot only after the final token is written to the client stream.",
    "When a cache entry is evicted, the next request for that conversation must rebuild its prefix from the beginning unless a checkpoint is available on disk.",
    "Measurements separate cold prefill, warm prefix reuse, steady decode, queue wait, and model loading so that different costs are not mixed into one number.",
    "The scheduler prefers to keep the active batch near the throughput plateau instead of admitting every waiting request at once and thrashing the expert cache.",
    "A small change in context length can move the balance between attention cost, KV capacity, expert cache room, and speculative verification cost.",
    "The client keeps the full message history, sends stable session identifiers, and preserves assistant replies as separate messages for prefix reuse.",
    "Every experiment records the model file, engine flags, workload id, cache state, concurrency, output limit, and raw request timings for audit.",
]
CODE_LINES = [
    "def process_request(item, cache, limit):",
    "    key = item.get('session_id') or item.get('prompt_hash')",
    "    cached = cache.lookup(key) if key else None",
    "    tokens = tokenize(item['text'])",
    "    if cached and cached.startswith(tokens[:len(cached)]):",
    "        reused = len(cached)",
    "    else:",
    "        reused = 0",
    "    budget = min(limit, max(0, len(tokens) + 512 - reused))",
    "    return {'reused': reused, 'budget': budget, 'ok': budget >= 0}",
]

def filler(rng, n_chars):
    out = []
    n = 0
    i = 0
    while n < n_chars:
        if i % 3 == 0:
            block = "\n".join(CODE_LINES) + "\n"
        else:
            block = " ".join(rng.choice(FILLER_PARAS) for _ in range(3)) + "\n"
        block = f"[section {i:05d}]\n" + block
        out.append(block)
        n += len(block)
        i += 1
    return "".join(out)[:n_chars]

def high_task(rng, variant, idx):
    head = f"// copy variant {variant} item {idx}\n"
    if variant == 0:
        rows = "\n".join(f"{i:04d},item-{idx}-{i},{(i*37+idx)%997},{'ACTIVE' if i%2 else 'IDLE'}" for i in range(90))
        body = f"Copy the following table exactly, including every line and comma, then output only the table:\n{head}{rows}\n"
    elif variant == 1:
        logs = "\n".join(f"2026-01-{(i%28)+1:02d} 12:{i%60:02d}:{(i*7)%60:02d} INFO worker={i%8} task={idx}-{i} status={('ok' if i%5 else 'retry')} ms={100+i*13}" for i in range(80))
        body = f"Repeat these log lines verbatim with no extra text:\n{head}{logs}\n"
    elif variant == 2:
        body = f"Return a JSON array of 25 objects. Each object has id 1..25, name 'record-{idx}-N', active true, score N*3, and tags ['alpha','beta']. Output only JSON.\n"
    else:
        body = f"Produce SQL INSERT statements for 30 rows in table events(id, kind, value). Rows are id=1..30, kind='click' for even ids else 'view', value=id*11+{idx}. Output only SQL.\n"
    return body

def medium_task(rng, variant, idx):
    if variant == 0:
        return f"Write a Python module implementing a bounded LRU cache with get, put, delete, stats, TTL, and a small unittest block. Use clear code and comments. Variant {idx}.\n"
    if variant == 1:
        return f"Refactor this code to add retries, structured logging, and input validation without changing its behavior:\n" + "\n".join(CODE_LINES) + f"\n# variant {idx}\n"
    if variant == 2:
        return f"Convert the following YAML-like service description into a Kubernetes Deployment manifest with resources, probes, and labels. Keep names consistent. Variant {idx}:\nservice: api-{idx}\nreplicas: 3\nport: 8080\nimage: registry/api:v{idx}\n"
    return f"Given a user request, return one JSON tool call with name and arguments only. Tool list: search(query,limit), create_ticket(title,priority), read_file(path,start,end). Request {idx}: find the latest log line about failed job {idx} in logs/job-{idx}.log.\n"

def low_task(rng, variant, idx):
    if variant == 0:
        return f"Explain in a detailed essay why distributed systems need backpressure and how it interacts with queueing, batching, and fairness. Use concrete examples. Variant {idx}.\n"
    if variant == 1:
        return f"Solve this problem step by step and justify each step: a machine processes {idx+3} jobs with setup cost {idx+5}, per-unit cost 7, and a budget of {100+idx*17}; find the minimum total cost under the stated constraints and discuss edge cases.\n"
    return f"Design a novel scheduling policy for a heterogeneous inference server with GPU, CPU, RAM, and SSD tiers. Compare tradeoffs, failure modes, and evaluation metrics. Variant {idx}.\n"


L2_CODE = """def parse_record(line):\n    parts = line.strip().split(',')\n    if len(parts) != 4:\n        raise ValueError('bad record')\n    key, kind, value, ts = parts\n    return {'key': key, 'kind': kind, 'value': int(value), 'ts': int(ts)}\n\ndef aggregate(rows, min_ts=0):\n    out = {}\n    for row in rows:\n        if row['ts'] < min_ts:\n            continue\n        bucket = out.setdefault(row['kind'], {'count': 0, 'sum': 0})\n        bucket['count'] += 1\n        bucket['sum'] += row['value']\n    return out\n"""

def l2_task(fam, i, seed):
    nonce = f"tune-seed-{seed}-{fam}-{i}"
    if fam == "code_gen":
        return f"Return only Python code for a robust streaming tokenizer that handles UTF-8, quotes, escapes, and comments. Nonce {nonce}. Include tests."
    if fam == "code_edit":
        return f"Edit the following code to add caching, streaming support, and bounded memory. Return the complete modified file:\n{L2_CODE}\n# request {i}: add a reset() method and make aggregate accept a batch iterator; nonce {nonce}"
    if fam == "json_struct":
        return f"Return a JSON array of 40 deployment objects. Each object: name 'svc-{i}-N', replicas N%4+1, env [{'{'}'key':'MODE','value':'prod'{'}'}], ports [8080]. Output JSON only. Nonce {nonce}."
    if fam == "sql_config":
        return f"Write a PostgreSQL migration creating tables users(id, email, created_at), orders(id, user_id, total_cents), and an index for recent orders. Then insert 12 sample rows. Nonce {nonce}."
    if fam == "tool_call":
        return f"Choose one tool call and output only JSON. Tools: search(query,limit), read_file(path,start,end), create_ticket(title,priority), run_sql(statement). Request: inspect why order {i} failed in logs/order.log around the last 20 lines. Nonce {nonce}."
    if fam == "doc_analysis":
        return f"Read the following prose and answer: what are the three main failure modes and which would you test first? Context: {filler(random.Random(seed+i), 12000)}\nQuestion case {i}. Nonce {nonce}."
    if fam == "math":
        return f"Solve step by step: minimize {i+3}x+{i+5}y subject to 2x+3y>=12, x+2y>={i+2}, x,y>=0. State bounds, optimum, and edge cases. Nonce {nonce}."
    return f"Write a detailed engineering narrative on designing a low-latency inference cache with SSD/RAM/VRAM tiers. Discuss eviction, prefill cost, fairness, and observability. Nonce {nonce}."

def build(level, ctx_chars, n_per_variant, seed, split):
    rng = random.Random(seed)
    tasks = []
    if level == "L1":
        for pred, fn, variants in [("high", high_task, 4), ("medium", medium_task, 4), ("low", low_task, 3)]:
            for v in range(variants):
                for i in range(n_per_variant):
                    prefix = filler(random.Random(seed + v * 100 + i), ctx_chars) if ctx_chars else ""
                    nonce = f"{split}-{pred}-{v}-{i}-{seed}"
                    task = fn(rng, v, i)
                    text = (f"Workload nonce: {nonce}\n\n" + ("Context material:\n" + prefix + "\n\n" if prefix else "") + task)
                    tasks.append({"id": f"l1_{split}_{pred}_v{v}_{i}", "level": "L1", "split": split,
                                  "family": pred, "variant": v, "context_chars": len(prefix),
                                  "predictability": pred, "max_tokens": 512, "messages": [{"role": "user", "content": text}]})
        shared_prefix = filler(random.Random(seed + 9001), ctx_chars) if ctx_chars else ""
        for i in range(n_per_variant):
            # same 30K prefix, different question; high predictability output
            body = f"Workload nonce: {split}-shared-{i}-{seed}\n\nContext material:\n{shared_prefix}\n\nUsing the context above, repeat the first 40 [section ...] headers in order, then answer variant {i} in one paragraph. Output only those headers and the paragraph."
            tasks.append({"id": f"l1_{split}_shared_{i}", "level": "L1", "split": split, "family": "shared",
                          "variant": i, "context_chars": len(shared_prefix), "predictability": "high",
                          "max_tokens": 512, "messages": [{"role": "user", "content": body}]})
            half = shared_prefix[:len(shared_prefix)*2//3]
            tail = filler(random.Random(seed + 12000 + i), max(1, len(shared_prefix)//3)) if shared_prefix else ""
            body2 = f"Workload nonce: {split}-partial-{i}-{seed}\n\nContext material:\n{half}{tail}\n\nRepeat the first 30 [section ...] headers and summarize this variant {i}."
            tasks.append({"id": f"l1_{split}_partial_{i}", "level": "L1", "split": split, "family": "partial",
                          "variant": i, "context_chars": len(half)+len(tail), "predictability": "high",
                          "max_tokens": 512, "messages": [{"role": "user", "content": body2}]})
        for i in range(n_per_variant):
            pred = ["high", "medium", "low"][i % 3]
            fn = {"high": high_task, "medium": medium_task, "low": low_task}[pred]
            prefix = filler(random.Random(seed + 15000 + i), ctx_chars) if ctx_chars else ""
            nonce = f"{split}-mixed-{pred}-{i}-{seed}"
            text = f"Workload nonce: {nonce}\n\n" + (f"Context material:\n{prefix}\n\n" if prefix else "") + fn(rng, i % 3, i)
            tasks.append({"id": f"l1_{split}_mixed_{pred}_{i}", "level": "L1", "split": split, "family": "mixed",
                          "variant": i, "context_chars": len(prefix), "predictability": pred,
                          "max_tokens": 512, "messages": [{"role": "user", "content": text}]})
    else:
        families = ["code_gen", "code_edit", "json_struct", "sql_config", "tool_call", "doc_analysis", "math", "open_prose"]
        for fam in families:
            for i in range(n_per_variant):
                prefix = ""
                text = (f"Workload nonce: {split}-{fam}-{i}-{seed}\n\n" +
                        f"Task ({fam}, case {i}). " + l2_task(fam, i, seed))
                tasks.append({"id": f"l2_{split}_{fam}_{i}", "level": "L2", "split": split,
                              "family": fam, "variant": i, "context_chars": 0,
                              "predictability": "mixed", "max_tokens": 512, "messages": [{"role": "user", "content": text}]})
    return tasks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["L1", "L2"], required=True)
    ap.add_argument("--split", choices=["tune", "holdout"], default="tune")
    ap.add_argument("--context-chars", type=int, default=6000)
    ap.add_argument("--per-variant", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tasks = build(a.level, a.context_chars, a.per_variant, a.seed + (0 if a.split == "tune" else 7919), a.split)
    meta = {"schema": 1, "generator": "gen_workloads.py", "version": VERSION, "level": a.level,
            "split": a.split, "seed": a.seed, "context_chars": a.context_chars,
            "per_variant": a.per_variant, "count": len(tasks), "tasks": tasks}
    raw = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(raw, encoding="utf-8")
    print(json.dumps({"out": str(a.out), "count": len(tasks), "bytes": len(raw.encode()),
                      "sha256": hashlib.sha256(raw.encode()).hexdigest()}))
if __name__ == "__main__":
    main()
