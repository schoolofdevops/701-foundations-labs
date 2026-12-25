"""Optional: a sliding window bounds the KV bytes only if keys older than the window are discarded.

Run from the labs folder:  uv run python m6/window.py
Part one uses your windowed_kv_bytes on the Mistral configuration. Part two builds a tiny Mistral-style model with
random weights (nothing downloaded) and counts what the library cache really keeps.
"""

import torch
from transformers import MistralConfig, MistralForCausalLM

from inferlab import configs, variants

cfg = configs.load_config("mistral")
try:
    per_token = variants.dense_kv_bytes_per_token(cfg, 2)
    print(f"window {cfg['sliding_window']}, dense formula {per_token:,} bytes per token at 2 bytes per number")
    for n in (1_000, 4_096, 20_000):
        print(f"{n:>7,} tokens: if old keys are discarded {variants.windowed_kv_bytes(cfg, 2, n):>13,} bytes; if all are kept {n * per_token:>13,} bytes")
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")

torch.manual_seed(0)
tiny = MistralConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, sliding_window=8)
model = MistralForCausalLM(tiny).eval()
with torch.inference_mode():
    for n in (6, 20, 40):
        cache = model(torch.arange(n)[None] % 100, use_cache=True).past_key_values
        print(f"tiny model, window 8, {n:>2} tokens processed: the library cache stores {cache.layers[0].keys.shape[2]} positions per layer")
