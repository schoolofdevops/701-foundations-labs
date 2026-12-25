"""Stream text that contains a stop string which arrives one letter at a time. With and without your hold_back.

Run from the labs folder:  uv run python m4/stop_string.py
"""

import importlib.util
from pathlib import Path

STOP = "STOP"
TOKENS = list("ok STOP never shown")  # one character per token, as a byte-level vocabulary can do

without = ""
for piece in TOKENS:
    without += piece
    if without.endswith(STOP):
        break
print(f"each piece shown at once, the stop string found afterwards:  {without!r}")

spec = importlib.util.spec_from_file_location("m4_optional", Path(__file__).resolve().parent / "optional.py")
mine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mine)
shown, pending = "", ""
try:
    for piece in TOKENS:
        safe, held, hit = mine.hold_back(pending + piece, STOP)
        shown += safe
        pending = held
        if hit:
            break
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
print(f"holding back what could still become the stop string:       {shown!r}")
