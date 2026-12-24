"""Checks the four functions you write in inferlab/attention.py.

Float32 comparisons use rtol 1e-5 and atol 1e-5. A failure names the check, never the expected numbers."""

import math

import pytest
import torch

import inferlab.attention as at

TOL = dict(rtol=1e-5, atol=1e-5)
LENGTHS = (1, 2, 3, 5, 8, 16, 33)


def _qkv(t, seed=0, heads=2, dim=4):
    g = torch.Generator().manual_seed(seed + t)
    return tuple(torch.randn(1, heads, t, dim, generator=g) for _ in range(3))


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_scores_dimensions_and_scaling():
    q, k, _ = _qkv(5)
    s = at.attention_scores(q, k)
    if tuple(s.shape) != (1, 2, 5, 5):
        _fail("attention_scores: one score for every query and key pair, dimensions (batch, heads, T, T)")
    want = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(4)
    if not torch.allclose(s, want, **TOL):
        _fail("attention_scores: values are off; check which axes you swap and what you divide by")


def test_mask_hides_exactly_the_future():
    s = torch.arange(1.0, 17.0).reshape(1, 1, 4, 4)
    m = at.apply_causal_mask(s)
    for i in range(4):
        for j in range(4):
            if j > i and not math.isinf(float(m[0, 0, i, j])):
                _fail(f"apply_causal_mask: the score of query {i} against key {j} comes from the future and must be -inf")
            if j <= i and float(m[0, 0, i, j]) != float(s[0, 0, i, j]):
                _fail(f"apply_causal_mask: the score of query {i} against key {j} is allowed and must be unchanged")
    if float(s[0, 0, 0, 1]) != 2.0:
        _fail("apply_causal_mask: do not change the input tensor in place")


def test_weights_are_rows_that_add_to_one_and_ignore_masked_entries():
    s = at.apply_causal_mask(torch.randn(1, 2, 6, 6, generator=torch.Generator().manual_seed(7)))
    w = at.attention_weights(s)
    if not torch.allclose(w.sum(dim=-1), torch.ones(1, 2, 6), **TOL):
        _fail("attention_weights: each row must add up to 1 (softmax along the last axis)")
    if float(torch.triu(w, diagonal=1).abs().max()) != 0.0:
        _fail("attention_weights: a masked score must get weight exactly 0")


def test_weighted_sum_mixes_values_by_the_weights():
    w = torch.tensor([[[[1.0, 0.0], [0.25, 0.75]]]])
    v = torch.tensor([[[[2.0, 0.0], [0.0, 4.0]]]])
    got = at.weighted_sum(w, v)
    if tuple(got.shape) != (1, 1, 2, 2):
        _fail("weighted_sum: the result has dimensions (batch, heads, T, D)")
    if not torch.allclose(got, torch.tensor([[[[2.0, 0.0], [0.5, 3.0]]]]), **TOL):
        _fail("weighted_sum: each output row is the weights of that row times the value rows")


def test_matches_reference_at_every_length():
    for t in LENGTHS:
        q, k, v = _qkv(t)
        with torch.inference_mode():
            mine, ref = at.causal_attention(q, k, v), at.reference_attention(q, k, v)
        if mine.shape != ref.shape:
            _fail(f"length {t}: dimensions differ from the reference")
        if not torch.allclose(mine, ref, **TOL):
            _fail(f"length {t}: output differs from the reference by more than 1e-5")


def test_a_later_token_never_changes_an_earlier_output():
    q, k, v = _qkv(6)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 5] += 3.0
    v2[:, :, 5] -= 3.0
    with torch.inference_mode():
        a, b = at.causal_attention(q, k, v), at.causal_attention(q, k2, v2)
    if not torch.allclose(a[:, :, :5], b[:, :, :5], **TOL):
        _fail("causality: changing the last token changed an earlier position; the mask lets the future through")


def test_block_with_your_attention_matches_the_block_with_the_reference():
    from inferlab.block import make_params, transformer_block

    p = make_params()
    x = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        mine = transformer_block(x, p, attention=at.causal_attention)
        ref = transformer_block(x, p, attention=at.reference_attention)
    if not torch.allclose(mine, ref, **TOL):
        _fail("block: the block output differs when your attention replaces the reference")
