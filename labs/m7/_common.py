"""Shared helpers for the module 7 scripts. SUPPLIED."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

D = 4096                 # the projection of this module: x (batch, 4096) times W (4096, 4096)
BYTES_PER_NUMBER = 4     # float32: the type the CPU kernels here use
BATCHES = (1, 128)       # the two batch sizes of the lab


def gb(x):
    """bytes per second -> GB/s, where 1 GB is 10^9 bytes (the way hardware makers publish bandwidth)."""
    return x / 1e9


def gflops(x):
    return x / 1e9


def load_json(path, what):
    if not os.path.exists(path):
        raise SystemExit(f"{path} is not there yet: {what}")
    with open(path) as f:
        return json.load(f)


def need(fn_name):
    """Import the learner's roofline functions, with a clear message for a stub."""
    from inferlab import roofline

    return roofline
