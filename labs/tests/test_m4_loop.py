"""Checks the loop you write in inferlab/loop.py: greedy choice, whole-sequence passes, and the three ways to stop.

The stopping tests use a scripted model: a function that says which token to choose at each step, so a test can
put an end-of-sequence id exactly where it wants one. A failure names the check, never the expected ids."""

import pytest
import torch

from inferlab import loop, tinylm

EOS = tinylm.EOS_IDS  # (8, 9): two ids that end a reply
V = len(tinylm.VOCAB)
PROMPT = tinylm.encode("the cat sat on the mat")


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def scripted(script):
    """A model that chooses script[0] first, then script[1], and so on (the last id repeats). Counts its calls."""
    calls = []

    def model_fn(ids):
        step = len(calls)
        calls.append(len(ids))
        logits = torch.zeros(V)
        logits[script[min(step, len(script) - 1)]] = 10.0
        return logits

    model_fn.calls = calls
    return model_fn


def test_stops_at_once_on_an_end_of_sequence_id():
    model = scripted([8])
    r = loop.generate(model, PROMPT, 10, EOS)
    if r.stop_reason != "eos":
        _fail("stop: an end-of-sequence id was chosen at the first step but stop_reason is not 'eos'")
    if len(model.calls) != 1:
        _fail(f"stop: the model was called {len(model.calls)} times; the loop must stop at once on the first end-of-sequence id")
    if r.ids != [8]:
        _fail("stop: the end-of-sequence id is the last id of the result")


def test_stops_after_several_tokens():
    model = scripted([1, 2, 3, 9, 4])
    r = loop.generate(model, PROMPT, 10, EOS)
    if r.ids != [1, 2, 3, 9]:
        _fail("stop: the result must be every chosen id up to and including the end-of-sequence id, and nothing after it")
    if r.stop_reason != "eos":
        _fail("stop: stop_reason must be 'eos'")
    if len(model.calls) != 4:
        _fail(f"stop: the model was called {len(model.calls)} times; the loop must not run after the end-of-sequence id")


def test_stops_on_either_end_of_sequence_id():
    for eos in EOS:
        r = loop.generate(scripted([1, eos]), PROMPT, 10, EOS)
        if r.stop_reason != "eos" or r.ids != [1, eos]:
            _fail(f"stop: the loop did not stop on end-of-sequence id {eos}; it must watch every id in eos_ids")


def test_stops_at_the_token_limit():
    model = scripted([1, 2, 3])
    r = loop.generate(model, PROMPT, 5, EOS)
    if len(r.ids) != 5 or len(model.calls) != 5:
        _fail(f"limit: expected exactly max_new_tokens=5 tokens and 5 passes, got {len(r.ids)} tokens and {len(model.calls)} passes")
    if r.stop_reason != "length":
        _fail("limit: stop_reason must be 'length' when max_new_tokens is reached")


def test_every_pass_gets_the_whole_sequence_so_far():
    model = scripted([1, 2, 3, 4])
    loop.generate(model, PROMPT, 4, EOS)
    if model.calls != [6, 7, 8, 9]:
        _fail(f"passes: each call must receive the prompt plus every token chosen so far (no cache yet); positions per call were {model.calls}")


def test_the_prompt_list_is_not_changed():
    prompt = list(PROMPT)
    loop.generate(scripted([1, 2]), prompt, 3, EOS)
    if prompt != PROMPT:
        _fail("prompt_ids was changed; copy it before you add tokens")


def test_greedy_loop_matches_an_independent_argmax_on_the_tiny_model():
    r = loop.generate(tinylm.tiny_model_fn(), PROMPT, 8, EOS)
    seq, want = list(PROMPT), []
    for _ in range(8):
        t = int(torch.argmax(tinylm.next_token_logits(seq)))
        want.append(t)
        seq.append(t)
        if t in EOS:
            break
    if r.ids != want:
        _fail("greedy: the ids differ from choosing the largest logit at every step on the tiny model")
