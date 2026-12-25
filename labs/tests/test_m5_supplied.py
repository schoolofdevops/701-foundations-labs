"""Checks the supplied parts of module 5 before you write anything: the cache holder, attention over stored keys, and the loop's counter."""

import math

import pytest
import torch

from inferlab import kvcache


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_cache_holder_counts_what_it_stores():
    cache = kvcache.KVCache(2)
    if cache.length != 0:
        _fail("holder: an empty cache must have length 0")
    cache.layers[0] = (torch.zeros(1, 2, 5, 4), torch.zeros(1, 2, 5, 4))
    cache.layers[1] = (torch.zeros(1, 2, 5, 4), torch.zeros(1, 2, 5, 4))
    if cache.length != 5 or cache.dims() != [(1, 2, 5, 4)] * 2:
        _fail("holder: length or dims does not follow the stored tensors")
    if cache.payload_bytes() != 2 * 2 * (1 * 2 * 5 * 4) * 4:
        _fail("holder: payload_bytes must add the bytes of every stored key and value")


def test_attention_over_stored_keys_ignores_hidden_ones():
    g = torch.Generator().manual_seed(3)
    q = torch.randn(1, 1, 1, 4, generator=g)
    k, v = torch.randn(1, 1, 3, 4, generator=g), torch.randn(1, 1, 3, 4, generator=g)
    hidden = torch.tensor([[False, False, True]])
    out = kvcache.cached_attention(q, k, v, hidden)
    ref = kvcache.cached_attention(q, k[:, :, :2], v[:, :, :2], torch.zeros(1, 2, dtype=torch.bool))
    if not torch.allclose(out, ref, atol=1e-6):
        _fail("attention: a hidden key still changed the result")


def test_query_heads_may_share_a_kv_head():
    g = torch.Generator().manual_seed(4)
    q = torch.randn(1, 4, 2, 4, generator=g)
    k, v = torch.randn(1, 2, 3, 4, generator=g), torch.randn(1, 2, 3, 4, generator=g)
    hidden = torch.zeros(2, 3, dtype=torch.bool)
    out = kvcache.cached_attention(q, k, v, hidden)
    if out.shape != (1, 4, 2, 4):
        _fail(f"sharing: output dimensions are {tuple(out.shape)}, one result per query head expected")
    same = kvcache.cached_attention(q[:, :2], k[:, :1].expand(1, 2, 3, 4), v[:, :1].expand(1, 2, 3, 4), hidden)
    if not torch.allclose(out[:, :2], same, atol=1e-6):
        _fail("sharing: the first two query heads must read the first kv head")
