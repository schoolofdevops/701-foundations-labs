"""Per-token KV bytes of the latent-attention configuration: compressed form against expanded form, from your two functions.

Run from the labs folder:  uv run python m6/latent.py
"""

from inferlab import configs, variants

cfg = configs.load_config("deepseek")
try:
    small, big = variants.latent_numbers_per_layer(cfg), variants.expanded_numbers_per_layer(cfg)
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")

layers, nb = cfg["num_hidden_layers"], 2  # bfloat16, 2 bytes per number
print(f"compressed: {small} numbers per token per layer -> {small * layers * nb:,} bytes per token over {layers} layers")
print(f"expanded:   {big:,} numbers per token per layer -> {big * layers * nb:,} bytes per token over {layers} layers")
print(f"expanded is {big / small:.1f} times the compressed form")
print(f"the dense formula with this file's kv heads would count: {variants.dense_kv_bytes_per_token(cfg, nb):,} bytes per token")
