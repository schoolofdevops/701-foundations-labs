"""A recorded case: a prediction made with the lab's method, and the measurement recorded next to it.

Run from the labs folder:  uv run python m7/recorded.py
The file m7/recorded/wrong_prediction.json is fixed: everyone reads the same numbers.
"""

import json

import _common
from _common import gb, gflops

r = _common.need("roofline")
with open("m7/recorded/wrong_prediction.json") as f:
    rec = json.load(f)
m, p = rec["machine"], rec["projection"]
try:
    flops = r.matmul_flops(p["batch"], p["d_in"], p["d_out"])
    nbytes = r.matmul_bytes(p["batch"], p["d_in"], p["d_out"], p["bytes_per_number"])
    i = r.arithmetic_intensity(flops, nbytes)
    ceiling = r.attainable_rate(i, m["bandwidth_bytes_per_s"], m["peak_flops"])
    who = r.limiting_resource(i, m["bandwidth_bytes_per_s"], m["peak_flops"])
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
got = rec["measured_flops_per_s"]
print(f"recorded machine: {gb(m['bandwidth_bytes_per_s']):.1f} GB/s, {gflops(m['peak_flops']):.1f} GFLOP/s")
print(f"projection: batch {p['batch']}, {p['d_in']} x {p['d_out']}, {p['bytes_per_number']} bytes per number "
      f"({p['d_in'] * p['d_out'] * p['bytes_per_number'] / 2**20:.0f} MiB of weights)")
print(f"prediction: {who}; ceiling {gflops(ceiling):.1f} GFLOP/s at {i:.2f} operations per byte")
print(f"recorded measurement: {gflops(got):.1f} GFLOP/s")
print(f"measured / ceiling: {got / ceiling:.2f}")
