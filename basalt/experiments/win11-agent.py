"""Run the repository's distinct 32K fixtures against a temporary Win11 Basalt server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time
from urllib.request import build_opener, ProxyHandler, Request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("prompts", type=Path)
parser.add_argument("--slots", type=int, default=8)
parser.add_argument("--context", type=int, default=65536)
parser.add_argument("--kv", default="int8")
parser.add_argument("--counts", type=int, nargs="+", default=[1, 8, 32])
parser.add_argument("--long-only", action="store_true")
parser.add_argument("--warm-pack", action="store_true")
parser.add_argument("--port", type=int, default=18097)
args = parser.parse_args()
root = Path(__file__).resolve().parent
model = root.parent / "qwen4_35b_a3b"
label = f"win11_agent_s{args.slots}_ctx{args.context}_{args.kv}"
if args.long_only:
    label += "_long"
out = root / "probe-results" / label
out.mkdir(parents=True, exist_ok=True)
flags = ["--host", "127.0.0.1", "--port", str(args.port), "--alias", "qwen4",
         "--max-running", str(args.slots), "--max-context", str(args.context),
         "--kv", args.kv, "--prefill", "8192", "--checkpoint-pool-mib", "1024",
         "--spec", "8", "--drafter", "dflash2"]
opener = build_opener(ProxyHandler({}))
prompts = [row["text"] for row in json.loads(args.prompts.read_text(encoding="utf-8"))["prompts"]]


def request(path, body=None, timeout=240):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(f"http://127.0.0.1:{args.port}{path}", data,
                  {"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def chat(messages, session):
    start = time.monotonic()
    r = request("/v1/chat/completions", {"model": "qwen4", "messages": messages,
                "max_tokens": 128, "temperature": 0, "enable_thinking": False,
                "session_id": session})
    return r["choices"][0]["message"], {
        "wall": time.monotonic() - start, "timings": r.get("timings"),
        "usage": r.get("usage"), "finish_reason": r["choices"][0]["finish_reason"]}


def run(count):
    conversations = [[{"role": "user", "content": f"Case {count}/{i}.\n{prompts[i]}"}]
                     for i in range(count)]
    for turn in (1, 2):
        start = time.monotonic()
        with ThreadPoolExecutor(count) as pool:
            jobs = [pool.submit(chat, messages, f"case-{count}-{i}")
                    for i, messages in enumerate(conversations)]
            replies = [job.result() for job in jobs]
        wall = time.monotonic() - start
        reqs = [row for _, row in replies]
        yield {"scenario": f"c{count}_32k_turn{turn}", "wall": wall,
               "agg_tps": sum(row["usage"]["completion_tokens"] for row in reqs) / wall,
               "reqs": reqs}
        for messages, (reply, _) in zip(conversations, replies):
            messages.extend([{"role": "assistant", "content": reply["content"] or ""},
                             {"role": "user", "content": "What would you test next? Give a concrete example."}])


def main():
    result = {"label": label, "model": str(model), "model_bytes": model.stat().st_size,
              "flags": flags, "scenarios": [], "explicit_pack_warmup": args.warm_pack}
    if args.warm_pack:
        with model.open("rb") as pack:
            while pack.read(16 * 1024 * 1024):
                pass
    with (out / "server.log").open("wb") as log:
        p = subprocess.Popen([str(root / "bin" / "basalt.exe"), "serve", str(model),
                              "--python", str(root / "runtime" / "python.exe"), *flags],
                             cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 150
            while True:
                if p.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Server did not become ready. See {out / 'server.log'}")
                try:
                    health = request("/health", timeout=2)
                    if health.get("loaded"):
                        break
                except OSError:
                    pass
                time.sleep(1)
            result["status_before"] = request("/v1/status", timeout=10)
            for i in range(3):
                chat([{"role": "user", "content": f"Warm-up {i}. List 20 ways to test a parser."}], f"warm-{i}")
            if args.long_only:
                content = "\n\n".join([*prompts, prompts[0]])
                tokens = request("/tokenize", {"content": content})["tokens"]
                if len(tokens) < args.context - 176:
                    raise ValueError("The fixtures are shorter than the requested context.")
                content = request("/detokenize", {"tokens": tokens[:args.context - 176]})["content"]
                start = time.monotonic()
                r = request("/v1/completions", {"model": "qwen4", "prompt": content,
                            "max_tokens": 16, "temperature": 0}, timeout=540)
                result["scenarios"].append({"scenario": "near_1m_solo", "wall": time.monotonic() - start,
                    "usage": r.get("usage"), "timings": r.get("timings"),
                    "finish_reason": r["choices"][0]["finish_reason"]})
                print(result["scenarios"][0], flush=True)
            else:
                for count in args.counts:
                    for row in run(count):
                        result["scenarios"].append(row)
                        print(row["scenario"], round(row["wall"], 2), round(row["agg_tps"], 2), flush=True)
        finally:
            (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            if p.poll() is None:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, timeout=10)
                p.wait(timeout=10)


if __name__ == "__main__":
    main()
