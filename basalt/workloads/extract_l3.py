#!/usr/bin/env python3
"""Extract sanitized multi-turn agent-history replay tasks from Pi session JSONL files."""
import argparse, json, re
from pathlib import Path

SANITIZE = [
    (re.compile(r"192\.168\.\d+\.\d+"), "192.0.2.10"),
    (re.compile(r"qkaiteam"), "REDACTED_KEY"),
    (re.compile(r"/home/z"), "/home/user"),
    (re.compile(r"Administrator@"), "admin@"),
]

def clean(s):
    for rx, repl in SANITIZE:
        s = rx.sub(repl, s)
    return s

def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for b in content:
            if isinstance(b, dict):
                if b.get("type") == "text":
                    out.append(b.get("text", ""))
                elif b.get("type") == "toolCall":
                    out.append(f"[tool call] {b.get('name')} {json.dumps(b.get('arguments', {}), ensure_ascii=False)[:400]}")
        return "\n".join(x for x in out if x)
    return ""

def load_messages(path):
    msgs = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("type") != "message":
            continue
        m = o.get("message", {})
        role = m.get("role")
        txt = text_of(m.get("content"))
        if not txt.strip():
            continue
        if role == "toolResult":
            msgs.append({"role": "user", "content": "[tool result]\n" + clean(txt)})
        elif role in ("system", "user", "assistant"):
            msgs.append({"role": role, "content": clean(txt)})
    return msgs

def build_task(msgs, end_idx, task_id, max_chars=120000):
    end_idx = max(1, min(end_idx, len(msgs)))
    chosen = msgs[:end_idx]
    # trim from the middle of early history to cap context, preserving system + latest turns
    total = sum(len(m["content"]) for m in chosen)
    if total > max_chars:
        keep = []
        budget = max_chars
        # always keep last messages first
        for m in reversed(chosen):
            if m["role"] == "system":
                continue
            c = len(m["content"])
            if c > budget and keep:
                break
            keep.append(m); budget -= c
        keep.reverse()
        sys = [m for m in chosen if m["role"] == "system"]
        chosen = sys + keep
    return {"id": task_id, "level": "L3", "family": "agent_replay", "variant": end_idx,
            "context_chars": sum(len(m["content"]) for m in chosen), "predictability": "mixed",
            "max_tokens": 256, "messages": chosen}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", action="append", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tasks = []
    for si, sp in enumerate(a.session):
        msgs = load_messages(sp)
        user_idx = [i for i, m in enumerate(msgs) if m["role"] == "user" and not m["content"].startswith("[tool result]")]
        # pick evenly spaced user turns near the end
        picks = user_idx[-a.turns:] if len(user_idx) > a.turns else user_idx
        for j, idx in enumerate(picks):
            tasks.append(build_task(msgs[:idx+1], idx+1, f"l3_{a.split}_s{si}_t{j}"))
    meta = {"schema": 1, "generator": "extract_l3.py", "version": "1", "level": "L3",
            "split": a.split, "count": len(tasks), "tasks": tasks,
            "note": "Pi session messages; toolResult mapped to user prefix [tool result]; tool calls kept as short text; IP/key redacted"}
    raw = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(raw, encoding="utf-8")
    print(json.dumps({"out": str(a.out), "count": len(tasks), "bytes": len(raw.encode())}))
if __name__ == "__main__":
    main()
