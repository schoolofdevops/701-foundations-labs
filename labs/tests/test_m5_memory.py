"""Checks kv_bytes_per_token against the bytes a real cache stores, for the tiny model and for configurations that share keys."""

import pytest
import torch

from inferlab import kvcache, tinylm


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_kv_bytes_per_token_matches_the_tiny_models_cache():
    cache = kvcache.KVCache(2)
    kvcache.forward_cached(tinylm.encode("the cat sat on the mat dog"), cache)
    k = cache.layers[0][0]
    per_token = kvcache.kv_bytes_per_token(len(cache.layers), k.shape[1], k.shape[3], k.element_size())
    if per_token * cache.length != cache.payload_bytes():
        _fail("bytes: your per-token figure times the positions does not equal the bytes the cache stores")


def test_kv_bytes_per_token_for_other_configurations():
    cases = [(4, 4, 8, 2, 512), (3, 1, 16, 4, 384), (10, 2, 32, 2, 2560), (1, 1, 1, 1, 2)]
    for layers, kv_heads, head_dim, nbytes, want in cases:
        got = kvcache.kv_bytes_per_token(layers, kv_heads, head_dim, nbytes)
        if got != want:
            _fail(f"bytes: layers={layers} kv_heads={kv_heads} head_dim={head_dim} bytes={nbytes} gave {got}")


def test_fewer_kv_heads_means_proportionally_fewer_bytes():
    full = kvcache.kv_bytes_per_token(6, 8, 64, 2)
    grouped = kvcache.kv_bytes_per_token(6, 2, 64, 2)
    single = kvcache.kv_bytes_per_token(6, 1, 64, 2)
    if not (full == 4 * grouped == 8 * single):
        _fail("sharing: 8 kv heads, 2 kv heads and 1 kv head must differ by a factor of 4 and 8")
