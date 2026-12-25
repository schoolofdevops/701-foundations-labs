"""Optional: the same estimate for a GPU, from two published figures. An ESTIMATE from a datasheet, not a measurement.

Run from the labs folder:  uv run python m7/gpu_estimate.py [bandwidth GB/s] [compute TFLOP/s]
Defaults are the two figures the NVIDIA A100 page lists (memory bandwidth 2,039 GB/s; BFLOAT16 Tensor Core 312 TFLOPS).
The projection is the same 4096 x 4096 one, with 2 bytes per number (bfloat16).
"""

import sys

import _common
from _common import D

r = _common.need("roofline")
bw = float(sys.argv[1]) * 1e9 if len(sys.argv) > 1 else 2039e9
peak = float(sys.argv[2]) * 1e12 if len(sys.argv) > 2 else 312e12
print(f"ESTIMATE from published figures: {bw / 1e9:,.0f} GB/s, {peak / 1e12:,.0f} TFLOP/s -> the two limits meet at {peak / bw:.1f} operations per byte")
print(f"{'batch':>6s} {'ops per byte':>13s} {'ceiling TFLOP/s':>16s}  limited by")
try:
    for batch in (1, 128):
        i = r.arithmetic_intensity(r.matmul_flops(batch, D, D), r.matmul_bytes(batch, D, D, 2))
        print(f"{batch:6d} {i:13.2f} {r.attainable_rate(i, bw, peak) / 1e12:16.2f}  {r.limiting_resource(i, bw, peak)}")
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
print("not measured: a real GPU reaches some fraction of these ceilings, and this script cannot say which")
