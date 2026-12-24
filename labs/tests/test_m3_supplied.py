"""Checks the supplied parts of module 3: projections, the position function and the block's dimensions.
These pass before you write anything."""

import torch

import inferlab.attention as at
from inferlab.block import make_params, transformer_block

TOL = dict(rtol=1e-5, atol=1e-5)


def test_projection_dimensions():
    p = make_params()
    x = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(0))
    q, k, v = at.project_qkv(x, p["w_q"], p["w_k"], p["w_v"], p["n_heads"])
    assert tuple(q.shape) == tuple(k.shape) == tuple(v.shape) == (1, 2, 5, 4)


def test_rotary_keeps_dimensions_and_length_of_each_vector():
    x = torch.randn(1, 2, 6, 4, generator=torch.Generator().manual_seed(1))
    y = at.apply_rotary(x)
    assert y.shape == x.shape
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), **TOL), "rotary turns vectors; it must not stretch them"


def test_rotary_makes_scores_depend_on_the_gap_between_positions():
    # The same query vector and key vector, placed 2 apart at two different places in the text.
    q = torch.randn(1, 1, 1, 4, generator=torch.Generator().manual_seed(2))
    k = torch.randn(1, 1, 1, 4, generator=torch.Generator().manual_seed(3))
    near = (at.apply_rotary(q, start=2) * at.apply_rotary(k, start=0)).sum()
    far = (at.apply_rotary(q, start=9) * at.apply_rotary(k, start=7)).sum()
    assert torch.allclose(near, far, **TOL), "scores must depend on the gap between positions, not on where they sit"


def test_rotary_start_continues_the_positions():
    x = torch.randn(1, 1, 6, 4, generator=torch.Generator().manual_seed(4))
    whole = at.apply_rotary(x)
    tail = at.apply_rotary(x[:, :, 3:], start=3)
    assert torch.allclose(whole[:, :, 3:], tail, **TOL), "start must be the position of the first token passed in"


def test_block_keeps_dimensions_and_adds_back():
    p = make_params()
    x = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(5))
    trace = []
    with torch.inference_mode():
        y = transformer_block(x, p, attention=at.reference_attention, trace=trace)
    assert y.shape == x.shape
    assert dict(trace)["q, k, v"] == (1, 2, 5, 4)
