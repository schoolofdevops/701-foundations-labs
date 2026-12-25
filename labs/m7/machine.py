"""Measure the two limits of this machine: how fast memory delivers bytes, and how fast the processor does operations.

Run from the labs folder:  uv run python m7/machine.py
Fixed thread count, warm-up calls, 15 repeats, the best repeat reported. The memory test reads a 256 MiB buffer,
far larger than any processor cache, so the bytes really come from main memory. Writes m7/machine.json.
"""

import json

import torch

import _common  # noqa: F401  (puts the labs folder on the path)
from inferlab import timing

threads = timing.set_threads()
BUFFER_MIB = 256
SQUARE = 2048

buf = torch.ones(BUFFER_MIB * 1024 * 1024 // 4, dtype=torch.float32)
read_s = timing.best_time(lambda: buf.sum())
bandwidth = timing.per_second(buf.numel() * 4, read_s)

a, b = torch.randn(SQUARE, SQUARE), torch.randn(SQUARE, SQUARE)
mm_s = timing.best_time(lambda: a @ b, repeats=15, warmup=3)
peak = timing.per_second(2 * SQUARE**3, mm_s)

with open(timing.MACHINE_FILE, "w") as f:
    json.dump({"threads": threads, "buffer_mib": BUFFER_MIB, "square": SQUARE, "dtype": "float32",
               "bandwidth_bytes_per_s": bandwidth, "peak_flops": peak}, f, indent=1)

print(f"threads {threads}, float32, best of 15 repeats after 3 warm-up calls")
print(f"memory bandwidth: {bandwidth/1e9:7.1f} GB/s   (read a {BUFFER_MIB} MiB buffer)")
print(f"compute rate:     {peak/1e9:7.1f} GFLOP/s (multiply two {SQUARE} x {SQUARE} matrices)")
print("saved m7/machine.json")
