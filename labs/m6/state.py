"""State a recurrent model keeps for one sequence, at three sequence lengths, from your recurrent_state_bytes.

Run from the labs folder:  uv run python m6/state.py
"""

from inferlab import configs, variants
from _common import BYTES, dtype_of

cfg = configs.load_config("mamba")
nb = BYTES[dtype_of(cfg)]
try:
    state = variants.recurrent_state_bytes(cfg, nb)
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")

per_layer = cfg["intermediate_size"] * (cfg["state_size"] + cfg["conv_kernel"])
print(f"per layer: {cfg['intermediate_size']} x ({cfg['state_size']} + {cfg['conv_kernel']}) = {per_layer:,} numbers; {cfg['num_hidden_layers']} layers; {nb} bytes per number")
for tokens in (10, 1_000, 100_000):
    print(f"after {tokens:>7,} tokens: {state:,} bytes ({state / 2**20:.4f} MiB)")

# For scale: the dense cache of the course's small model, from its configuration (module 5's formula, your function from Part 2)
small = configs.load_small_model_config()
per_token = variants.dense_kv_bytes_per_token(small, BYTES[dtype_of(small)])
print(f"for scale: the small model's dense cache costs {per_token:,} bytes per token at the type its configuration lists ({dtype_of(small)})")
print(f"so its cache holds as many bytes as this whole state after {state / per_token:,.0f} tokens")
