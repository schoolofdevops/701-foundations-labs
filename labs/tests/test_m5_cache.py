"""Checks the cache you write in inferlab/kvcache.py and that a cached loop gives the same logits as an uncached one.

Tolerance for every logit comparison: absolute 1e-5 and relative 1e-4 (torch.allclose). A failure names the check, never the expected numbers."""

import pytest
import torch

from inferlab import kvcache, tinylm
from inferlab.loop import generate

ATOL, RTOL = 1e-5, 1e-4
PROMPT = tinylm.encode("the cat sat on the mat")
CONTINUATION = tinylm.encode("dog ran to the")  # fixed, so the comparison does not depend on what the model would choose


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_append_puts_new_after_stored_and_changes_nothing():
    a, b = torch.arange(8.0).reshape(1, 1, 2, 4), torch.arange(8.0, 20.0).reshape(1, 1, 3, 4)
    a0, b0 = a.clone(), b.clone()
    out = kvcache.append(a, b)
    if out.shape != (1, 1, 5, 4):
        _fail(f"append: dimensions are {tuple(out.shape)}")
    if not (torch.equal(out[:, :, :2], a0) and torch.equal(out[:, :, 2:], b0)):
        _fail("append: the new positions must come after the stored ones, in order")
    if not (torch.equal(a, a0) and torch.equal(b, b0)):
        _fail("append: an input was changed")
    if not torch.equal(kvcache.append(None, b), b0):
        _fail("append: with nothing stored yet the result is the new tensor")


def test_offset_mask_for_one_query_many_keys_and_many_queries():
    one = kvcache.offset_mask(1, 7)
    if one.shape != (1, 7) or one.any():
        _fail("mask: one new query at the end of 7 positions must see all 7")
    whole = kvcache.offset_mask(5, 5)
    if not torch.equal(whole, torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)):
        _fail("mask: with every position new, the mask must match the causal mask of module 3")
    part = kvcache.offset_mask(2, 5)
    if part.shape != (2, 5) or [int((~r).sum()) for r in part] != [4, 5]:
        _fail("mask: the number of keys each of the last 2 queries may see is wrong")


def test_prefill_logits_match_the_uncached_model():
    cache = kvcache.KVCache(len(tinylm.PARAMS["blocks"]))
    got = kvcache.forward_cached(PROMPT, cache)
    want = tinylm.next_token_logits(PROMPT)
    if not torch.allclose(got, want, atol=ATOL, rtol=RTOL):
        _fail(f"prefill: logits differ from the uncached model by up to {(got - want).abs().max():.2e}")


def test_every_decode_step_matches_the_uncached_model():
    cache = kvcache.KVCache(len(tinylm.PARAMS["blocks"]))
    kvcache.forward_cached(PROMPT, cache)
    seq = list(PROMPT)
    for step, tok in enumerate(CONTINUATION, start=1):
        seq.append(tok)
        got = kvcache.forward_cached([tok], cache)
        want = tinylm.next_token_logits(seq)
        if not torch.allclose(got, want, atol=ATOL, rtol=RTOL):
            _fail(f"decode step {step}: logits differ from the uncached model by up to {(got - want).abs().max():.2e}")


def test_cache_length_and_dimensions_per_layer():
    cache = kvcache.KVCache(2)
    kvcache.forward_cached(PROMPT, cache)
    for tok in CONTINUATION:
        kvcache.forward_cached([tok], cache)
    total = len(PROMPT) + len(CONTINUATION)
    if cache.length != total:
        _fail(f"length: the cache holds {cache.length} positions, the sequence has {total}")
    if any(d[0] != 1 or d[2] != total for d in cache.dims()) or len(cache.dims()) != 2:
        _fail(f"dimensions: {cache.dims()} (one entry per layer, positions on the third axis)")


def test_cached_loop_chooses_the_same_tokens_and_runs_fewer_positions():
    plain = generate(tinylm.tiny_model_fn(), PROMPT, 8, tinylm.EOS_IDS)
    fn = kvcache.cached_model_fn()
    cached = generate(fn, PROMPT, 8, tinylm.EOS_IDS)
    if cached.ids != plain.ids or cached.stop_reason != plain.stop_reason:
        _fail("loop: the cached loop chose different tokens from the uncached loop")
    n = len(plain.ids)
    if fn.processed != [len(PROMPT)] + [1] * (n - 1):
        _fail(f"positions: the cached loop ran {fn.processed} positions per call")


def test_a_wrong_position_start_breaks_the_logits():
    cache = kvcache.KVCache(2)
    kvcache.forward_cached(PROMPT, cache)
    seq = list(PROMPT) + [CONTINUATION[0]]
    got = kvcache.forward_cached([CONTINUATION[0]], cache, rotary_start=0)
    if torch.allclose(got, tinylm.next_token_logits(seq), atol=ATOL, rtol=RTOL):
        _fail("position: starting the new token at position 0 should NOT match; the comparison is too loose to notice")
