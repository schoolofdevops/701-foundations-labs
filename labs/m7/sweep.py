"""Print the prediction for the projection at batch sizes 1 to 1024, from YOUR functions and your machine's two limits.
A batch of 128 rows can be 128 requests decoded together or one 128-token prompt prefilled: to the projection both are 128 rows.

Run from the labs folder:  uv run python m7/sweep.py
"""

import _common
from _common import BYTES_PER_NUMBER, D, gflops
from inferlab import timing

r = _common.need("roofline")
m = timing.load_machine()
bw, peak = m["bandwidth_bytes_per_s"], m["peak_flops"]
print(f"{'rows':>6s} {'ops per byte':>13s} {'ceiling GFLOP/s':>16s}  limited by")
try:
    for rows in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        i = r.arithmetic_intensity(r.matmul_flops(rows, D, D), r.matmul_bytes(rows, D, D, BYTES_PER_NUMBER))
        print(f"{rows:6d} {i:13.2f} {gflops(r.attainable_rate(i, bw, peak)):16.1f}  {r.limiting_resource(i, bw, peak)}")
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
