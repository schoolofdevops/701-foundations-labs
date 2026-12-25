"""Read the KV cache of the course's small model after a short prompt, and compare it with the formula.

Run from the labs folder:  uv run python m5/real_cache.py
The model loads in float32 and runs a short prompt once, then three cached decode steps. Nothing here is a speed test.
"""

import sys
import time

import torch

from inferlab import adapter, kvcache

t0 = time.perf_counter()
tokenizer, model, _, eos_ids = adapter.load_real()
print(f"model loaded in {time.perf_counter() - t0:.0f} s", flush=True)

cfg = model.config
n_layers = cfg.num_hidden_layers
n_kv = cfg.num_key_value_heads
head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
print(f"from the configuration: {n_layers} layers, {cfg.num_attention_heads} query heads, {n_kv} kv heads, head dimension {head_dim}", flush=True)

ids = adapter.chat_ids(tokenizer, "Say hello.")
x = torch.tensor([ids])
with torch.inference_mode():
    out = model(input_ids=x, use_cache=True, logits_to_keep=1)  # prefill: the cache is filled
    cache = out.past_key_values
    for _ in range(3):  # three decode steps: one new token each, on top of the stored ones
        tok = out.logits[0, -1].argmax().view(1, 1)
        ids.append(int(tok))
        out = model(input_ids=tok, cache=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values

k0 = cache.layers[0].keys
print(f"after prefill and 3 decode steps: {len(ids)} tokens in the sequence; layer 0 keys have dimensions {tuple(k0.shape)}, type {k0.dtype}", flush=True)
stored = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size() for l in cache.layers)
tokens_held = k0.shape[2]
predicted = kvcache.kv_bytes_per_token(n_layers, n_kv, head_dim, k0.element_size())
print(f"predicted per token: {predicted} bytes; stored per token: {stored // tokens_held} bytes ({stored} bytes for {tokens_held} tokens)", flush=True)
print(f"formula equals what is stored: {predicted * tokens_held == stored}", flush=True)
print("REAL CACHE DONE", flush=True)
