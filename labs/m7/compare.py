"""Set the prediction beside the measurement for the two batch sizes.

Run from the labs folder:  uv run python m7/compare.py
Needs m7/machine.json (Part 1) and m7/measured.json (Part 4).
"""

import _common
from _common import BATCHES, BYTES_PER_NUMBER, D, gflops, load_json
from inferlab import timing

r = _common.need("roofline")
m = timing.load_machine()
bw, peak = m["bandwidth_bytes_per_s"], m["peak_flops"]
measured = load_json("m7/measured.json", "run  uv run python m7/measure.py  first.")["flops_per_s"]
try:
    rows = []
    for b in BATCHES:
        i = r.arithmetic_intensity(r.matmul_flops(b, D, D), r.matmul_bytes(b, D, D, BYTES_PER_NUMBER))
        c = r.attainable_rate(i, bw, peak)
        rows.append((b, r.limiting_resource(i, bw, peak), c, measured[str(b)]))
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
print(f"{'batch':>6s}  {'predicted limit':<17s} {'ceiling':>9s} {'measured':>9s} {'measured / ceiling':>19s}")
for b, who, c, got in rows:
    print(f"{b:6d}  {who:<17s} {gflops(c):9.1f} {gflops(got):9.1f} {got / c:19.2f}")
print("rates in GFLOP/s; a ratio of 1.00 would mean the measurement sits exactly on the ceiling")
