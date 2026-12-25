"""Checks your six worksheet functions with fixed inputs. Every expected number was counted by hand; no weights are loaded.
A failure names the check, never the expected number."""

import pytest

from inferlab import capacity

TINY = {"model_type": "plain", "hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 16, "vocab_size": 10, "tie_word_embeddings": True}
UNTIED = dict(TINY, tie_word_embeddings=False)
# fields of the course's small model and of a 7B-class model (the same fields as their config.json files)
SMALL = {"model_type": "qwen2", "hidden_size": 896, "num_hidden_layers": 24, "num_attention_heads": 14,
         "num_key_value_heads": 2, "intermediate_size": 4864, "vocab_size": 151936, "tie_word_embeddings": True}
SEVEN_B = {"model_type": "mistral", "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32,
           "num_key_value_heads": 8, "intermediate_size": 14336, "vocab_size": 32000, "tie_word_embeddings": False}


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_output_matrix_is_counted_once():
    if capacity.output_head_parameters(TINY) != 0:
        _fail("tied: a tied output matrix adds no parameters of its own")
    if capacity.output_head_parameters(UNTIED) != 80:
        _fail("untied: an untied output matrix is vocab_size x hidden_size numbers")
    if capacity.parameter_count(TINY) != 1272 or capacity.parameter_count(UNTIED) != 1352:
        _fail("count: a tiny configuration, tied or untied, gave a different parameter count")
    if capacity.parameter_count(SMALL) != 494_032_768 or capacity.parameter_count(SEVEN_B) != 7_241_732_096:
        _fail("count: a configuration of a real model gave a different parameter count")


def test_kv_cache_bytes():
    cases = [(SMALL, 4, 1, 1, 24_576), (SMALL, 4, 1024, 8, 201_326_592), (SMALL, 2, 1024, 1, 12_582_912),
             (SEVEN_B, 2, 4096, 8, 4_294_967_296), (dict(TINY, head_dim=5), 1, 3, 2, 240)]
    for cfg, nbytes, tokens, seqs, want in cases:
        got = capacity.kv_cache_bytes(cfg, nbytes, tokens, seqs)
        if got != want:
            _fail(f"kv: {cfg['num_hidden_layers']} layers, {nbytes} bytes, {tokens} tokens, {seqs} sequences gave {got}")


def test_logits_bytes():
    cases = [(SMALL, 1, 4, 607_744), (SMALL, 1016, 4, 617_467_904), (SEVEN_B, 4096, 2, 262_144_000), (TINY, 0, 4, 0)]
    for cfg, kept, nbytes, want in cases:
        got = capacity.logits_bytes(cfg, kept, nbytes)
        if got != want:
            _fail(f"logits: {kept} positions at {nbytes} bytes gave {got}")


def test_estimate_has_five_parts_and_the_total_is_their_sum():
    got = capacity.estimate(TINY, 2, 10, 3, 100, positions_kept=1)
    want = {"weights": 2544, "kv_cache": 960, "workspace": 20, "overhead": 100, "total": 3624}
    if set(got) != set(want):
        _fail("estimate: the dict needs exactly the keys weights, kv_cache, workspace, overhead and total")
    for key, value in want.items():
        if got[key] != value:
            _fail(f"estimate: '{key}' is wrong for the tiny configuration")


def test_only_the_kv_cache_grows_with_sequences():
    one = capacity.estimate(SMALL, 4, 1024, 1, 0)
    eight = capacity.estimate(SMALL, 4, 1024, 8, 0)
    if any(one[k] != eight[k] for k in ("weights", "workspace", "overhead")):
        _fail("sequences: weights, workspace and overhead do not grow with the number of sequences")
    if eight["kv_cache"] != 8 * one["kv_cache"]:
        _fail("sequences: the KV cache grows in step with the number of sequences")


def test_fits_at_the_boundary():
    if not capacity.fits(900, 1000, 0.10):
        _fail("fits: a total exactly at the usable part still fits")
    if capacity.fits(901, 1000, 0.10):
        _fail("fits: one byte over the usable part does not fit")
    if not capacity.fits(1000, 1000, 0.0) or capacity.fits(1001, 1000, 0.0):
        _fail("fits: with no headroom the whole capacity is usable")


def test_max_sequences():
    # fixed part of the tiny worksheet: 2,544 + 20 + 100 = 2,664; each sequence of 10 tokens adds 320
    cases = [(5000, 0.0, 7), (5000, 0.1, 5), (3624, 0.0, 3), (3623, 0.0, 2), (2663, 0.0, 0), (100, 0.0, 0)]
    for cap, headroom, want in cases:
        got = capacity.max_sequences(TINY, 2, 10, cap, headroom, 100)
        if got != want or not isinstance(got, int):
            _fail(f"max: capacity {cap}, headroom {headroom} gave {got!r}; it must be a whole number")
