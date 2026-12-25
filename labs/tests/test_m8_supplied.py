"""Checks the supplied parts of module 8 before you write anything: the weight count of everything but the output matrix,
the process-memory reader and the recorded measurement."""

import json
import os

import pytest

from inferlab import capacity, procmem

LABS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A tiny configuration, counted by hand: 8 numbers per position, 2 layers, 4 query heads of length 2, 2 kv heads.
TINY = {"model_type": "plain", "hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 16, "vocab_size": 10}


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_body_parameters_of_a_tiny_configuration():
    # embedding 10 x 8 = 80; per layer: attention 8x8 + 2 x 8x4 + 8x8 = 192, feed-forward 3 x 8 x 16 = 384, two norms 16 = 592; final norm 8
    if capacity.body_parameters(TINY) != 80 + 2 * 592 + 8:
        _fail("body: the supplied count of everything but the output matrix changed")


def test_qwen2_family_adds_the_three_biases():
    biased = dict(TINY, model_type="qwen2")
    if capacity.body_parameters(biased) - capacity.body_parameters(TINY) != 2 * (8 + 2 * 4):
        _fail("body: the qwen2 family adds a bias to query, key and value in every layer")


def test_process_memory_reader_returns_bytes():
    cur, peak = procmem.current_bytes(), procmem.peak_bytes()
    if not (isinstance(cur, int) and isinstance(peak, int) and cur > 0 and peak > 0):
        _fail("procmem: current and peak must both be positive whole numbers of bytes")
    if not procmem.method():
        _fail("procmem: method() must say what the two numbers are")


def test_recorded_measurement_is_complete():
    with open(os.path.join(LABS, "m8", "recorded", "measured.json")) as f:
        rec = json.load(f)
    for stage in ("before loading", "after loading", "with the cache held", "after freeing the cache"):
        if any(k not in rec["stages"].get(stage, {}) for k in ("current", "peak")):
            _fail(f"recorded: stage '{stage}' has no current and peak")
    for key in ("method", "parameter_bytes", "cache_bytes", "tokens_held"):
        if key not in rec:
            _fail(f"recorded: the recorded measurement has no '{key}'")
