#!/usr/bin/env python3
"""Build a realistic, diverse prompt corpus for benchmarking.

Token-exact prompt construction uses the running llama-server /tokenize
endpoint.  Result is cached in prompts.json.

Usage:  python3 make_prompts.py [--port 8080] [--force]
"""
import json
import argparse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "prompts.json"

# Diverse sources: C++ inference code, Python, docs/markdown, shell, JSON-ish.
SOURCES = [
    "/home/z/llama.cpp/src/llama-context.cpp",
    "/home/z/llama.cpp/src/llama-kv-cache.cpp",
    "/home/z/llama.cpp/src/llama-graph.cpp",
    "/home/z/llama.cpp/src/llama-model.cpp",
    "/home/z/llama.cpp/src/llama-memory-hybrid-idx.cpp",
    "/home/z/llama.cpp/src/llama-vocab.cpp",
    "/home/z/llama.cpp/src/models/qwen4exp.cpp",
    "/home/z/llama.cpp/ggml/src/ggml-cuda.cu",
    "/home/z/llama.cpp/tools/server/server-context.cpp",
    "/home/z/llama.cpp/common/speculative.cpp",
    "/home/z/llama.cpp/common/arg.cpp",
    "/home/z/llama.cpp/convert_hf_to_gguf.py",
    "/home/z/llama.cpp/README.md",
    "/home/z/llama.cpp/docs/build.md",
    "/home/z/qwen4/llama.cpp/bench.py",
    "/home/z/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ3_XXS/bench6.py",
    "/home/z/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7/config.json",
]

TASKS = [
    "\n\nTask: review the code above and identify three concrete bugs with file-level reasoning.",
    "\n\nTask: write a unit test that reproduces the failure described above.",
    "\n\nTask: summarize the design of this module in 10 bullet points.",
    "\n\nTask: propose a minimal patch that reduces memory usage. Show the diff.",
    "\n\nTask: explain the data flow between these components, step by step.",
    "\n\nTool schema: {\"name\":\"search\",\"arguments\":{\"query\":\"string\"}}\nCall the tool to locate the faulty branch.",
]

TOOL_TAIL = (
    '\n\n<tool_call>\n{"name": "read_file", "arguments": {"path": "src/llama-context.cpp", '
    '"start": 1, "end": 120}}\n</tool_call>\n'
)


def tok_count(port, text):
    body = json.dumps({"content": text}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return len(json.loads(r.read())["tokens"])


def trim_to_tokens(port, text, n):
    """Binary search the longest char prefix whose token count is <= n."""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tok_count(port, text[:mid]) <= n:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def load_corpus():
    parts = []
    for fp in SOURCES:
        p = Path(fp)
        if not p.exists():
            continue
        t = p.read_text(errors="ignore")
        parts.append(f"// file: {p.name}\n" + t)
    return "\n\n".join(parts)


def build(port, corpus, target_tokens, start_frac, task_idx, extra=""):
    # rotate the corpus start so each stream sees a different prefix
    n = len(corpus)
    off = int(n * start_frac) % (n // 2)
    text = corpus[off:] + "\n\n" + corpus[:off]
    tail = TASKS[task_idx % len(TASKS)] + extra
    want = target_tokens - tok_count(port, tail)
    body = trim_to_tokens(port, text, want)
    prompt = body + tail
    return prompt, tok_count(port, prompt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if OUT.exists() and not a.force:
        d = json.loads(OUT.read_text())
        print(f"prompts.json exists: {len(d['prompts'])} long, {len(d['short'])} short")
        return

    corpus = load_corpus()
    print("corpus chars:", len(corpus))

    prompts = []
    for i in range(32):
        tgt = 32000
        p, n = build(a.port, corpus, tgt, i / 35.0, i, TOOL_TAIL if i % 3 == 0 else "")
        prompts.append({"text": p, "tokens": n, "target": tgt})
        print(f"  long[{i}] {n} tokens")

    long64 = []
    for i in range(3):
        p, n = build(a.port, corpus, 60000, 0.31 + i * 0.11, i + 2)
        long64.append({"text": p, "tokens": n, "target": 60000})
        print(f"  long64[{i}] {n} tokens")

    short = []
    for i in range(20):
        p, n = build(a.port, corpus, 512, i / 23.0, i)
        short.append({"text": p, "tokens": n, "target": 512})

    # shared prefix: one 30K doc, eight small distinct suffixes (agent fan-out)
    base_text, base_n = build(a.port, corpus, 30000, 0.07, 0)
    shared_pref = base_text.rsplit("\n\nTask:", 1)[0]
    shared_pref_n = tok_count(a.port, shared_pref)
    suffixes = [
        "\n\nTask: grep for `n_ctx_seq` and list every call site.",
        "\n\nTask: extract the struct definition of `llama_memory_context`.",
        "\n\nTask: find any off-by-one in the batch allocation path.",
        "\n\nTask: rewrite the logging calls to use structured fields.",
        "\n\nTask: list all TODOs and rank them by risk.",
        "\n\nTask: describe the KV cache layout in one paragraph.",
        "\n\nTask: identify functions longer than 200 lines.",
        "\n\nTask: produce a call graph for the prefill path.",
    ]
    shared = {"prefix": shared_pref, "prefix_tokens": shared_pref_n,
              "suffixes": [{"text": s, "tokens": tok_count(a.port, s)} for s in suffixes]}
    print(f"  shared prefix {shared_pref_n} tokens + {len(suffixes)} suffixes")

    data = {"prompts": prompts, "long64": long64, "short": short, "shared": shared}
    OUT.write_text(json.dumps(data))
    print("wrote", OUT, f"{OUT.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
