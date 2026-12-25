"""Optional: time ONE decode step of a small random model at batch 1 and batch 32, and set it beside the memory floor.

Run from the labs folder:  uv run python m7/loop_time.py
The model is built from a configuration with random weights (nothing is downloaded): 4 layers, hidden size 1024, float32.
A decode step here is one new token per sequence, over a cache holding 16 earlier tokens per sequence.
"""

import torch
from transformers import MistralConfig, MistralForCausalLM

import _common
from _common import gb
from inferlab import timing

r = _common.need("roofline")
timing.set_threads()
m = timing.load_machine()
cfg = MistralConfig(vocab_size=1000, hidden_size=1024, intermediate_size=2816, num_hidden_layers=4,
                    num_attention_heads=8, num_key_value_heads=8, max_position_embeddings=64)
torch.manual_seed(0)
model = MistralForCausalLM(cfg).eval()
weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
try:
    floor = r.memory_time_floor(weight_bytes, m["bandwidth_bytes_per_s"])
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
print(f"weights: {weight_bytes / 2**20:.0f} MiB; memory floor for one step at {gb(m['bandwidth_bytes_per_s']):.1f} GB/s: {floor * 1000:.2f} ms")
steps = {}
with torch.inference_mode():
    for batch in (1, 32):
        prompt = torch.randint(0, 1000, (batch, 16))
        cache = model(prompt, use_cache=True).cache
        nxt = torch.randint(0, 1000, (batch, 1))

        def step():
            model(nxt, cache=cache, use_cache=True)
            cache.crop(-1)

        steps[batch] = timing.best_time(step, repeats=10)
        print(f"batch {batch:3d}: {steps[batch] * 1000:8.2f} ms per step, {steps[batch] / floor:6.2f} times the floor")
print(f"step time at batch 32 / step time at batch 1: {steps[32] / steps[1]:.2f}")
