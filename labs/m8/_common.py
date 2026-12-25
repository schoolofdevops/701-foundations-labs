"""Shared helpers for the module 8 scripts. SUPPLIED."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MIB = 2**20
GIB = 2**30
WORKSHEET = "m8/worksheet.json"
ESTIMATE = "m8/estimate.json"
MEASURED = "m8/measured.json"


def mib(n):
    """bytes -> text in MiB (2^20 bytes), one decimal, thousands separated."""
    return f"{n / MIB:,.1f}"


def load_json(path, what):
    if not os.path.exists(path):
        raise SystemExit(f"{path} is not there yet: {what}")
    with open(path) as f:
        return json.load(f)


def need_capacity():
    """Import the learner's worksheet functions."""
    from inferlab import capacity

    return capacity


def small_model_config():
    """The configuration file of the course's small model, read from your cache. No weights are loaded."""
    from inferlab import configs

    return configs.load_small_model_config()
