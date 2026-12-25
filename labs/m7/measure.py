"""Time the projection  y = x W  (x: batch x 4096, W: 4096 x 4096, float32) at two batch sizes.

Run from the labs folder:  uv run python m7/measure.py
Same method as machine.py: fixed threads, warm-up, 20 repeats, best repeat. Writes m7/measured.json.
"""

import json

import torch

from _common import BATCHES, D
from inferlab import timing

timing.set_threads()
W = torch.randn(D, D)
out = {}
print(f"projection x ({'batch'} x {D}) times W ({D} x {D}), float32, {W.numel() * 4 / 2**20:.0f} MiB of weights")
for batch in BATCHES:
    x = torch.randn(batch, D)
    seconds = timing.best_time(lambda: x @ W, repeats=20)
    rate = timing.per_second(2 * batch * D * D, seconds)
    out[str(batch)] = rate
    print(f"batch {batch:4d}: {seconds * 1000:8.3f} ms per call, {rate / 1e9:7.1f} GFLOP/s")
with open("m7/measured.json", "w") as f:
    json.dump({"d": D, "flops_per_s": out}, f, indent=1)
print("saved m7/measured.json")
