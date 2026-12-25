"""Checks the supplied parts of module 6 before you write anything: the three configuration files are in your cache and readable."""

import pytest

from inferlab import configs, variants


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_three_configurations_are_downloaded_and_pinned():
    for name in ("deepseek", "mamba", "mistral"):
        try:
            cfg = configs.load_config(name)
        except SystemExit as e:
            _fail(f"download: {e}")
        if "model_type" not in cfg or "num_hidden_layers" not in cfg:
            _fail(f"download: the file for {name} does not look like a model configuration")


def test_head_dimension_is_read_or_derived():
    if variants.head_dim_of({"head_dim": 7, "hidden_size": 64, "num_attention_heads": 4}) != 7:
        _fail("head dimension: a named head_dim must be used as it is")
    if variants.head_dim_of({"hidden_size": 64, "num_attention_heads": 4}) != 16:
        _fail("head dimension: without a named one, it is hidden size divided by query heads")


def test_small_model_configuration_is_readable_without_weights():
    cfg = configs.load_small_model_config()
    if "num_key_value_heads" not in cfg:
        _fail("small model: its configuration has no num_key_value_heads")
