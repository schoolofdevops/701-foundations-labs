"""Count the weights of the small model from its configuration, each number once.

Run from the labs folder:  uv run python m8/weights.py
Nothing is loaded except one small configuration file.
"""

import _common

c = _common.need_capacity()
cfg = _common.small_model_config()
try:
    total = c.parameter_count(cfg)
    head = c.output_head_parameters(cfg)
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
twice = c.body_parameters(cfg) + cfg["vocab_size"] * cfg["hidden_size"]
print("the small model, read from its configuration (no weights loaded)")
print(f"parameters, each counted once:     {total:>14,}")
print(f"output matrix counted on its own:  {head:>14,}   (tie_word_embeddings: {cfg.get('tie_word_embeddings')})")
print(f"weights in float32 (4 bytes):      {_common.mib(total * 4):>11} MiB")
print(f"weights in bfloat16 (2 bytes):     {_common.mib(total * 2):>11} MiB")
print(f"if the output matrix were counted a second time: {twice:,} parameters")
