"""Checks the supplied parts of module 4: the tiny model, the text buffer and temperature.
These pass before you write anything, so they use the reference attention and do not need your module 3."""

import torch

import inferlab.attention as at
from inferlab import tinylm
from inferlab.sampling import probabilities
from inferlab.textbuffer import ByteVocab, TextBuffer

TOL = dict(rtol=1e-5, atol=1e-5)


def test_tiny_model_gives_one_score_per_word_and_is_repeatable():
    ids = tinylm.encode("the cat sat on the mat")
    a = tinylm.next_token_logits(ids, attention=at.reference_attention)
    b = tinylm.next_token_logits(ids, attention=at.reference_attention)
    assert tuple(a.shape) == (len(tinylm.VOCAB),)
    assert torch.equal(a, b), "the same ids must give the same logits"


def test_text_buffer_holds_back_half_a_character():
    v = ByteVocab()
    buf = TextBuffer(v.decode)
    pieces = [buf.push(i) for i in v.encode("caf\u00e9")]
    assert pieces == ["c", "a", "f", "", "\u00e9"]
    assert buf.flush() == ""


def test_text_buffer_flush_gives_back_what_is_still_held():
    v = ByteVocab()
    buf = TextBuffer(v.decode)
    assert buf.push(v.encode("\u00e9")[0]) == ""
    assert buf.flush() == "\ufffd"


def test_temperature_changes_the_probabilities_not_their_order():
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0])
    cold, hot = probabilities(logits, 0.5), probabilities(logits, 2.0)
    assert float(cold[0]) > float(hot[0])
    assert torch.equal(torch.argsort(cold), torch.argsort(hot))
    assert torch.allclose(cold.sum(), torch.tensor(1.0), **TOL)
