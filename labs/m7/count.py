"""Print the operations and the bytes of the projection at the two batch sizes, using YOUR two functions.

Run from the labs folder:  uv run python m7/count.py
"""

import _common
from _common import BATCHES, BYTES_PER_NUMBER, D

r = _common.need("roofline")
try:
    rows = [(b, r.matmul_flops(b, D, D), r.matmul_bytes(b, D, D, BYTES_PER_NUMBER)) for b in BATCHES]
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
print(f"projection {D} x {D}, float32 ({BYTES_PER_NUMBER} bytes per number)")
print(f"{'batch':>6s} {'operations':>16s} {'bytes moved':>14s}")
for b, f, n in rows:
    print(f"{b:6d} {f:16,d} {n:14,d}")
(b1, f1, n1), (b2, f2, n2) = rows
print(f"batch {b1} -> {b2}: operations grow {f2 / f1:.1f} times, bytes grow {n2 / n1:.2f} times")
