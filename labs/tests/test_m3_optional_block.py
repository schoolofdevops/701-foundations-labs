"""Optional section: your rms_norm and feed_forward in m3/optional_block.py against the supplied ones."""

import importlib.util
from pathlib import Path

import pytest
import torch

import inferlab.block as supplied

PATH = Path(__file__).parent.parent / "m3" / "optional_block.py"
TOL = dict(rtol=1e-5, atol=1e-5)


def _mine():
    spec = importlib.util.spec_from_file_location("optional_block", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_rms_norm_matches_supplied():
    x = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(2)) * 3
    w = torch.rand(8, generator=torch.Generator().manual_seed(3)) + 0.5
    if not torch.allclose(_mine().rms_norm(x, w), supplied.rms_norm(x, w), **TOL):
        _fail("rms_norm: differs from the supplied one; check the mean is of the squares, along the last axis, before the root")


def test_rms_norm_gives_unit_root_mean_square():
    x = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(4)) * 10
    y = _mine().rms_norm(x, torch.ones(8))
    rms = torch.sqrt((y * y).mean(dim=-1))
    if not torch.allclose(rms, torch.ones(1, 5), rtol=1e-3, atol=1e-3):
        _fail("rms_norm: with weight 1, each position's root mean square must be 1")


def test_feed_forward_matches_supplied():
    p = supplied.make_params()
    x = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(5))
    if not torch.allclose(_mine().feed_forward(x, p["w_up"], p["w_down"]), supplied.feed_forward(x, p["w_up"], p["w_down"]), **TOL):
        _fail("feed_forward: differs from the supplied one; widen, keep the positive numbers, narrow")


def test_block_with_your_parts_matches_supplied_block():
    p = supplied.make_params()
    x = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(6))
    m = _mine()
    with torch.inference_mode():
        a = supplied.transformer_block(x, p)
        b = supplied.transformer_block(x, p, norm=m.rms_norm, ffn=m.feed_forward)
    if not torch.allclose(a, b, **TOL):
        _fail("block: the block changes when your normalization and feed-forward replace the supplied ones")
