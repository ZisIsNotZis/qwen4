"""Basalt v0.8.0 held-prompt guard. Run from D:\\basalt with runtime\\python.exe.

A request thread passes generate_batched on its way to the engine's PROMPT handle; the
engine keeps 64 + 4 * slots handles and drops the oldest when full, so hundreds of
queued requests lose their held prompt (HTTP 500 "the held prompt is gone").  This
gates generate_batched with a 64-slot semaphore, holding the permit through PFREE.
--undo restores the two original files from the .before-multimodel-guard backups.
"""
import hashlib
import sys
import textwrap
from pathlib import Path

ROOT = Path("serve/engine")
P = ROOT / "process.py"
BATCH = ROOT / "process_batch.py"
BP = ROOT / "process.py.before-multimodel-guard"
BB = ROOT / "process_batch.py.before-multimodel-guard"
UNDO = "--undo" in sys.argv

def write_crlf(path: Path, text: str) -> None:
    compile(text, str(path), "exec")
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))

raw_p = (BP if BP.exists() else P).read_bytes()
raw_b = (BB if BB.exists() else BATCH).read_bytes()
if not UNDO and (BP.exists() and BB.exists() and b"prompt_capacity.acquire" in P.read_bytes()):
    print("already patched")
    raise SystemExit(0)
if UNDO:
    if not (BP.exists() and BB.exists()):
        raise SystemExit("no .before-multimodel-guard backups")
    P.write_bytes(BP.read_bytes())
    BATCH.write_bytes(BB.read_bytes())
    print("restored", hashlib.sha256(P.read_bytes()).hexdigest()[:12], hashlib.sha256(BATCH.read_bytes()).hexdigest()[:12])
    raise SystemExit(0)
s = raw_p.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
needle = "            self.prompt_lock = threading.Lock()         # one held prompt asked at a time: its answers come in order\n"
if needle not in s:
    raise SystemExit("Unrecognized process.py; review the prompt lifetime first.")
if "self.prompt_capacity" not in s:
    s = s.replace(needle, needle + "            self.prompt_capacity = threading.BoundedSemaphore(64)  # keep held prompts under engine cap\n", 1)
t = raw_b.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
if "prompt_capacity.acquire" not in t:
    a = t.index("        if not self.alive():", t.index("    def generate_batched("))
    z = t.index("\n    def _generate_batched(", a)
    body = t[a:z]
    t = t[:a] + (
        "        # Wait before holding a prompt, and keep the permit through PFREE (engine prompt cap).\n"
        "        while not self.prompt_capacity.acquire(timeout=0.25):\n"
        "            if cancel is not None and cancel.is_set():\n"
        "                return\n"
        "        try:\n" + textwrap.indent(body, "    ") +
        "\n        finally:\n            self.prompt_capacity.release()\n"
    ) + t[z:]
compile(s, str(P), "exec")
compile(t, str(BATCH), "exec")
if not BP.exists(): BP.write_bytes(raw_p)
if not BB.exists(): BB.write_bytes(raw_b)
write_crlf(P, s)
write_crlf(BATCH, t)
print("patched", hashlib.sha256(P.read_bytes()).hexdigest()[:12], hashlib.sha256(BATCH.read_bytes()).hexdigest()[:12])
