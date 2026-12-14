"""Apply once from D:\\basalt with runtime\\python.exe. --undo restores the exact original."""
import hashlib
from pathlib import Path
import sys
import textwrap

path = Path("serve/engine/process.py")
backup = path.with_suffix(".py.before-prompt-guard")
raw = path.read_bytes()
original = backup.read_bytes() if backup.exists() else raw
if hashlib.sha256(original).hexdigest() != "c809689e108b68ff1cd75a6e3f36affcce90e2e282f55d34fc5fd166df9a42d5":
    raise SystemExit("Unrecognized desktop build. Review the new handle lifetime before patching.")
s = original.decode().replace("\r\n", "\n")
s = s.replace("            self.slot_cv = threading.Condition()\n", """            self.slot_cv = threading.Condition()
            # v0.7.2 Runtime::prompts_cap is 64 + 4 * slots. Keep the gate across restarts.
            self.prompt_capacity = threading.BoundedSemaphore(64)
""", 1)
start = s.index("        if not self.alive():", s.index("    def generate_batched("))
end = s.index("\n    def _generate_batched(", start)
s = s[:start] + """        # Wait before PROMPT, and keep the permit through PFREE even on close/error.
        while not self.prompt_capacity.acquire(timeout=0.25):
            if cancel is not None and cancel.is_set():
                return
        try:
""" + textwrap.indent(s[start:end], "    ") + """        finally:
            self.prompt_capacity.release()
""" + s[end:]
compile(s, str(path), "exec")
patched = s.replace("\n", "\r\n").encode()
if raw not in (original, patched):
    raise SystemExit("Local edits detected.")
if not backup.exists():
    backup.write_bytes(original)
tmp = path.with_suffix(".py.guard.tmp")
tmp.write_bytes(original if "--undo" in sys.argv else patched)
tmp.replace(path)
print("process.py", hashlib.sha256(path.read_bytes()).hexdigest())
