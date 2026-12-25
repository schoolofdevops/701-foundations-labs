"""Checks the two optional functions in m4/optional.py. A failure names the check, never the expected values."""

import importlib.util
from pathlib import Path

import pytest
import torch


def _mine():
    spec = importlib.util.spec_from_file_location("m4_optional", Path(__file__).resolve().parents[1] / "m4" / "optional.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_a_stop_string_in_the_text_is_cut_out():
    safe, held, hit = _mine().hold_back("ok STOP and more", "STOP")
    if not hit or safe != "ok " or held != "":
        _fail("hold_back: when the whole stop string is in the text, hit is True and safe is only the text before it")


def test_the_start_of_a_stop_string_is_held_back():
    h = _mine().hold_back
    for text, want_safe, want_held in [("ok S", "ok ", "S"), ("ok STO", "ok ", "STO"), ("ok SS", "ok S", "S")]:
        safe, held, hit = h(text, "STOP")
        if hit or safe != want_safe or held != want_held:
            _fail(f"hold_back: for the text ending {text[-3:]!r} the end that could still become the stop string must be held back, and nothing else")


def test_text_that_cannot_start_the_stop_string_is_shown_at_once():
    safe, held, hit = _mine().hold_back("ok A", "STOP")
    if safe != "ok A" or held != "" or hit:
        _fail("hold_back: text that does not end in the start of the stop string is all safe")


def test_a_stop_string_split_across_tokens_never_reaches_the_user():
    h = _mine().hold_back
    shown, pending = "", ""
    for piece in ["ok ", "S", "T", "O", "P", " more"]:
        safe, held, hit = h(pending + piece, "STOP")
        shown += safe
        pending = held
        if hit:
            break
    if shown != "ok " or "S" in shown:
        _fail("hold_back: a stop string that arrives one letter at a time must not be shown, not even its first letters")


def test_top_k_keeps_the_k_largest_in_order():
    keep = _mine().top_k_keep
    probs = torch.tensor([0.1, 0.4, 0.05, 0.3, 0.15])
    if keep(probs, 2) != [1, 3]:
        _fail("top_k_keep: k=2 must give the ids of the two largest probabilities, largest first")
    if keep(probs, 1) != [1]:
        _fail("top_k_keep: k=1 is the greedy choice")
    if sorted(keep(probs, 99)) != [0, 1, 2, 3, 4]:
        _fail("top_k_keep: k larger than the vocabulary keeps every id")
