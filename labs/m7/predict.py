"""Predict the ceiling and the limiting resource of the projection at the two batch sizes, from YOUR functions
and the two limits of your machine (m7/machine.json).

Run from the labs folder:  uv run python m7/predict.py
"""

import _common
from _common import BATCHES, BYTES_PER_NUMBER, D, gb, gflops
from inferlab import timing

r = _common.need("roofline")
m = timing.load_machine()
bw, peak = m["bandwidth_bytes_per_s"], m["peak_flops"]
try:
    rows = []
    for b in BATCHES:
        f, n = r.matmul_flops(b, D, D), r.matmul_bytes(b, D, D, BYTES_PER_NUMBER)
        i = r.arithmetic_intensity(f, n)
        rows.append((b, i, r.attainable_rate(i, bw, peak), r.limiting_resource(i, bw, peak)))
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
print(f"your machine: {gb(bw):.1f} GB/s, {gflops(peak):.1f} GFLOP/s -> the two limits meet at {peak / bw:.1f} operations per byte")
print(f"{'batch':>6s} {'ops per byte':>13s} {'ceiling GFLOP/s':>16s}  limited by")
for b, i, c, who in rows:
    print(f"{b:6d} {i:13.2f} {gflops(c):16.1f}  {who}")
