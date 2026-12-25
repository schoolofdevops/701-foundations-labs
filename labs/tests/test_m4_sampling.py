"""Checks top-p sampling: the kept set, repeatability with a seed, membership, and the small-top-p limit.

Comparisons are about ids, not floats, and nothing here compares sampled text across machines.
A failure names the check, never the expected ids."""

import pytest
import torch

from inferlab import loop, tinylm
from inferlab.sampling import make_top_p_sampler, probabilities, top_p_keep

EOS = tinylm.EOS_IDS
PROMPT = tinylm.encode("the cat sat on the mat")
LOGITS = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0])


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def expected_keep(probs, top_p):
    """An independent version for the tests: walk down the sorted probabilities until the total reaches top_p."""
    order = sorted(range(len(probs)), key=lambda i: -float(probs[i]))
    kept, total = [], 0.0
    for i in order:
        kept.append(i)
        total += float(probs[i])
        if total >= top_p:
            break
    return kept


def test_kept_set_is_exactly_the_expected_ids_including_the_token_that_crosses():
    probs = probabilities(LOGITS)
    for p in (0.5, 0.8, 0.9, 0.99):
        if sorted(top_p_keep(probs, p)) != sorted(expected_keep(probs, p)):
            _fail(f"kept set: for top_p {p} the ids differ; the token that carries the total across top_p is kept too")


def test_same_seed_with_the_generator_reset_repeats_the_output():
    def run(seed):
        sampler = make_top_p_sampler(1.0, 0.9, seed)
        return loop.generate(tinylm.tiny_model_fn(), PROMPT, 8, EOS, choose=sampler).ids

    if run(7) != run(7):
        _fail("seed: two runs with the same seed and a new sampler gave different ids")
    if len({tuple(run(s)) for s in range(1, 6)}) == 1:
        _fail("seed: five different seeds gave the same ids; the random draw is not reaching the output")


def test_every_sampled_token_is_inside_the_kept_set():
    seen = []

    def spy(ids):
        logits = tinylm.next_token_logits(ids)
        seen.append(logits)
        return logits

    sampler = make_top_p_sampler(1.3, 0.8, 3)
    r = loop.generate(spy, PROMPT, 8, EOS, choose=sampler)
    for step, (logits, token) in enumerate(zip(seen, r.ids)):
        keep = expected_keep(probabilities(logits, 1.3), 0.8)
        if token not in keep:
            _fail(f"membership: the token chosen at step {step} lies outside the kept set")


def test_a_very_small_top_p_gives_the_greedy_result():
    greedy_ids = loop.generate(tinylm.tiny_model_fn(), PROMPT, 8, EOS).ids
    sampled = loop.generate(tinylm.tiny_model_fn(), PROMPT, 8, EOS, choose=make_top_p_sampler(1.0, 0.0001, 5)).ids
    if sampled != greedy_ids:
        _fail("small top_p: a top_p of 0.0001 must keep only the most likely token and so match greedy")
