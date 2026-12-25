"""Run the batch-1 projection on a small and a large weight matrix, and set the bytes per second the formula
counts beside your own memory bandwidth.

Run from the labs folder:  uv run python m7/cache_test.py
"""

import torch

from _common import BYTES_PER_NUMBER
from inferlab import timing

timing.set_threads()
m = timing.load_machine()
print(f"your memory bandwidth: {m['bandwidth_bytes_per_s'] / 1e9:.1f} GB/s")
print(f"{'d':>5s} {'weights MiB':>12s} {'counted GB/s':>13s} {'counted / bandwidth':>20s}")
for d in (512, 4096):
    W, x = torch.randn(d, d), torch.randn(1, d)
    seconds = timing.best_time(lambda: x @ W, repeats=30)
    counted = (d * d + 2 * d) * BYTES_PER_NUMBER / seconds
    print(f"{d:5d} {d * d * BYTES_PER_NUMBER / 2**20:12.1f} {counted / 1e9:13.1f} {counted / m['bandwidth_bytes_per_s']:20.2f}")
print("counted GB/s: the bytes the formula says move, divided by the time one call took")
