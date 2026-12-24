"""Checks the hand-filled worksheet against PyTorch. Hand numbers are rounded to
4 decimals, so the tolerance is 1e-3 on exponentials and sums, 5e-4 on probabilities.

A failure names the field and the position, never the right number."""

import json
import math
import os
from pathlib import Path

import pytest

import inferlab.tinymodel as tm

SHEET = Path(os.environ.get("WORKSHEET", Path(__file__).parent.parent / "m2" / "worksheet.json"))


def _fail(message):
    pytest.fail(message, pytrace=False)


def _sheet():
    return json.loads(SHEET.read_text())


def _truth():
    # Computed with plain Python, not with your code, and never printed.
    hidden = tm.EMBEDDING[4].tolist()
    logits = [sum(h * tm.OUTPUT[k][j].item() for k, h in enumerate(hidden)) for j in range(5)]
    exps = [math.exp(x) for x in logits]
    total = sum(exps)
    return logits, exps, total, [x / total for x in exps]


def _get(field):
    value = _sheet()[field]
    if value is None or (isinstance(value, list) and any(v is None for v in value)):
        _fail(f"{field}: still empty. Fill every null in m2/worksheet.json")
    return value


def _same_list(field, want, tol):
    got = _get(field)
    if len(got) != len(want):
        _fail(f"{field}: expected {len(want)} entries, found {len(got)}")
    for i, (g, w) in enumerate(zip(got, want)):
        if abs(g - w) > tol:
            _fail(f"{field}: your value for token {i} is off by more than {tol}")


def _same(field, want, tol):
    if abs(_get(field) - want) > tol:
        _fail(f"{field}: your value is off by more than {tol}")


def test_dimensions():
    if _get("logits_dims") != [1, 3, 5]:
        _fail("logits_dims: logits have one entry per batch, per position, per vocabulary token")


def test_last_position_logits():
    _same_list("last_position_logits", _truth()[0], 1e-3)


def test_exponentials_and_sum():
    _same_list("exp_of_logits", _truth()[1], 1e-3)
    _same("sum_of_exp", _truth()[2], 1e-3)


def test_probabilities():
    _same_list("probabilities", _truth()[3], 5e-4)
    if abs(sum(_get("probabilities")) - 1.0) > 1e-3:
        _fail("probabilities: they must add up to 1")


def test_greedy_and_draw():
    probs = _truth()[3]
    if _get("greedy_id") != max(range(5), key=lambda i: probs[i]):
        _fail("greedy_id: the id with the largest probability")
    u, total, expected = _sheet()["u"], 0.0, 4
    for i, p in enumerate(probs):
        total += p
        if u < total:
            expected = i
            break
    if _get("drawn_id") != expected:
        _fail("drawn_id: the first id whose running total is above u")


def test_embedding_bytes():
    if _get("embedding_bytes_float32") != tm.EMBEDDING.numel() * 4:
        _fail("embedding_bytes_float32: count the numbers in EMBEDDING, then multiply by 4")
