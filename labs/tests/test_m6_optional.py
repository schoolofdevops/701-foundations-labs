"""Checks windowed_kv_bytes (optional section): bounded by the window, and equal to the dense figure below it."""

import pytest

from inferlab import variants


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_window_bounds_the_bytes():
    cfg = {"num_hidden_layers": 4, "num_key_value_heads": 2, "hidden_size": 64, "num_attention_heads": 4, "sliding_window": 10}
    per_token = variants.dense_kv_bytes_per_token(cfg, 2)
    for n in (3, 10, 11, 500):
        if variants.windowed_kv_bytes(cfg, 2, n) != min(n, 10) * per_token:
            _fail(f"window: wrong bytes for {n} tokens")
