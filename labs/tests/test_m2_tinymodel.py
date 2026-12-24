"""Checks the code in inferlab/tinymodel.py. Float32 comparisons use rtol 1e-5, atol 1e-6."""

import pytest
import torch

import inferlab.tinymodel as tm

TOL = dict(rtol=1e-5, atol=1e-6)
IDS = [0, 2, 4]
EXPECTED_LOGITS = torch.tensor([1.0, 3.0, 1.0, 1.0, 2.0])
EXPECTED_PROBS = torch.tensor([0.07629, 0.56376, 0.07629, 0.07629, 0.20738])


def _close(name, got, want, **tol):
    """Fail with the name of the check only: never print the expected numbers."""
    if not torch.allclose(got, want, **tol):
        bad = [i for i in range(len(want)) if not torch.allclose(got[i], want[i], **tol)]
        pytest.fail(f"{name}: your value for token(s) {bad} is off by more than the tolerance", pytrace=False)


def test_embed_dims_and_rows():
    out = tm.embed(IDS)
    assert tuple(out.shape) == (1, 3, 3)
    assert torch.equal(out[0, 2], torch.tensor([0.0, 1.0, 1.0]))


def test_to_logits_dims():
    assert tuple(tm.to_logits(tm.embed(IDS)).shape) == (1, 3, 5)


def test_last_position_selects_last_position_and_batch():
    x = torch.arange(15.0).reshape(1, 3, 5)
    out = tm.last_position(x)
    assert tuple(out.shape) == (5,)
    assert torch.equal(out, torch.tensor([10.0, 11.0, 12.0, 13.0, 14.0]))


def test_logits_values():
    got = tm.last_position(tm.to_logits(tm.embed(IDS)))
    _close('logits', got, EXPECTED_LOGITS, **TOL)


def test_softmax_values_and_sum():
    p = tm.softmax(EXPECTED_LOGITS)
    _close('softmax', p, EXPECTED_PROBS, atol=1e-4)
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-6)


def test_greedy_and_draw():
    probs, g, d = tm.forward(IDS, u=0.7)
    if g != 1:
        pytest.fail("greedy: not the id with the largest probability", pytrace=False)
    for u, want in ((0.7, 2), (0.05, 0), (0.60, 1)):
        if tm.forward(IDS, u=u)[2] != want:
            pytest.fail(f"draw: wrong id for u = {u}. Take the first id whose running total is above u", pytrace=False)


def test_forward_runs_with_gradients_off():
    saved = tm.EMBEDDING
    tm.EMBEDDING = saved.clone().requires_grad_(True)
    try:
        probs, _, _ = tm.forward(IDS)
        assert not probs.requires_grad, "run the pass under torch.inference_mode() or torch.no_grad()"
    finally:
        tm.EMBEDDING = saved
