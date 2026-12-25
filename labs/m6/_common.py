"""Shared helpers for the module 6 scripts. SUPPLIED."""

from inferlab import configs

BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}


def dtype_of(cfg):
    """The numeric type the configuration says the weights are stored in (a recommendation, not what a runtime must use)."""
    return cfg.get("torch_dtype") or cfg.get("dtype")


def all_configs():
    return {
        "small model": configs.load_small_model_config(),
        "mistral": configs.load_config("mistral"),
        "deepseek": configs.load_config("deepseek"),
        "mamba": configs.load_config("mamba"),
    }
