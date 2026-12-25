"""Checks stream_text: the streamed text must equal the whole decoded text, for text that is not plain English.

The fixture has an accent (2 bytes), Chinese characters (3 bytes each) and an emoji (4 bytes), so characters
are split across tokens. A failure names the check, never the expected text."""

import pytest
import torch

from inferlab import loop
from inferlab.textbuffer import BYTE_EOS_IDS, ByteVocab, TextBuffer

TEXT = "caf\u00e9 \u4f60\u597d \U0001f600 ok"
V = ByteVocab()
N_VOCAB = 258


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def byte_model(text):
    ids = V.encode(text) + [BYTE_EOS_IDS[0]]
    state = {"n": 0}

    def model_fn(seq):
        logits = torch.zeros(N_VOCAB)
        logits[ids[min(state["n"], len(ids) - 1)]] = 10.0
        state["n"] += 1
        return logits

    return model_fn, ids


def _run():
    model_fn, ids = byte_model(TEXT)
    pieces = []
    r = loop.stream_text(model_fn, [], len(ids) + 5, BYTE_EOS_IDS, TextBuffer(V.decode), pieces.append)
    return r, pieces, ids


def test_streamed_text_equals_the_whole_decoded_text():
    r, pieces, ids = _run()
    streamed = "".join(pieces)
    if streamed != V.decode([i for i in r.ids if i not in BYTE_EOS_IDS]):
        _fail("stream: the streamed text differs from decoding all the ids at once; emit what flush gives at the end")
    if streamed != TEXT:
        _fail("stream: the streamed text differs from the text the model was scripted to write")


def test_no_piece_holds_half_a_character():
    _, pieces, _ = _run()
    if any("\ufffd" in p for p in pieces):
        _fail("stream: a piece contains a broken character; emit only what the buffer returns")


def test_empty_pieces_are_not_emitted_and_the_stop_token_is_not_text():
    r, pieces, ids = _run()
    if any(p == "" for p in pieces):
        _fail("stream: emit was called with an empty piece")
    if len(pieces) >= len(ids):
        _fail("stream: expected fewer pieces than tokens, because some tokens are half a character")
    if r.stop_reason != "eos":
        _fail("stream: the run must stop on the end-of-sequence id")


def test_loop_without_a_callback_still_works():
    model_fn, ids = byte_model("ab")
    r = loop.generate(model_fn, [], 10, BYTE_EOS_IDS)
    if r.ids != ids:
        _fail("generate must work when on_token is None")
