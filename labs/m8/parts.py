"""KV cache and logits workspace of the small model, from its configuration.

Run from the labs folder:  uv run python m8/parts.py
"""

import _common

c = _common.need_capacity()
cfg = _common.small_model_config()
try:
    kv1 = c.kv_cache_bytes(cfg, 4, 1024, 1)
    kv8 = c.kv_cache_bytes(cfg, 4, 1024, 8)
    last = c.logits_bytes(cfg, 1, 4)
    every = c.logits_bytes(cfg, 1016, 4)
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
print(f"KV cache, float32: {cfg['num_hidden_layers']} layers, {cfg['num_key_value_heads']} kv heads, head dimension {c.head_dim_of(cfg)}")
print(f"  1 sequence of 1,024 tokens:  {_common.mib(kv1):>8} MiB")
print(f"  8 sequences of 1,024 tokens: {_common.mib(kv8):>8} MiB")
print(f"logits, float32: {cfg['vocab_size']:,} scores per position")
print(f"  keep the last position only: {_common.mib(last):>8} MiB")
print(f"  keep all 1,016 positions:    {_common.mib(every):>8} MiB")
