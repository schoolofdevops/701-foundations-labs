"""Measure the memory of this process around a real model: before loading, after loading, with a cache held, after freeing it.

Run from the labs folder:  uv run python m8/measure_memory.py
It loads the course's small model once in float32 (the slow step), runs one prompt of 1,016 tokens (prefill), then 8
decode steps, so the cache holds 1,024 tokens. Nothing is timed for speed. Each line shows the current and the peak
memory of the process; the peak is the most it has held since it started. Writes m8/measured.json.
"""

import gc
import json
import time

import psutil
import torch

from inferlab import adapter, procmem

PROMPT_TOKENS = 1016
DECODE_STEPS = 8
MIB = 2**20
stages = {}


def note(label):
    cur, peak = procmem.current_bytes(), procmem.peak_bytes()
    rss = psutil.Process().memory_info().rss
    stages[label] = {"current": cur, "peak": peak, "resident_set": rss}
    print(f"{label:<28s} current {cur / MIB:9,.1f} MiB   peak {peak / MIB:9,.1f} MiB", flush=True)


print(f"memory is read as: {procmem.method()}", flush=True)
note("before loading")

t0 = time.perf_counter()
tokenizer, model, _, _ = adapter.load_real()
print(f"model loaded in {time.perf_counter() - t0:.0f} s", flush=True)
note("after loading")
param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

text = "The quick brown fox jumps over the lazy dog. " * 200
ids = tokenizer(text, add_special_tokens=False)["input_ids"][:PROMPT_TOKENS]
assert len(ids) == PROMPT_TOKENS, "the prompt text is too short"
with torch.inference_mode():
    out = model(input_ids=torch.tensor([ids]), use_cache=True, logits_to_keep=1)  # prefill: fills the cache, gives the first token
    cache = out.past_key_values
    for _ in range(DECODE_STEPS):  # decode: one new token each, on top of the stored ones
        tok = out.logits[0, -1].argmax().view(1, 1)
        out = model(input_ids=tok, cache=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
held = cache.layers[0].keys.shape[2]
cache_bytes = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size() for l in cache.layers)
note("with the cache held")
print(f"tensors: parameters {param_bytes / MIB:,.1f} MiB, cache {cache_bytes / MIB:,.1f} MiB for {held:,} tokens", flush=True)

del out, cache
gc.collect()
note("after freeing the cache")
print(f"for comparison only, resident set size after loading: {stages['after loading']['resident_set'] / MIB:,.1f} MiB", flush=True)

with open("m8/measured.json", "w") as f:
    json.dump({"method": procmem.method(), "stages": stages, "parameter_bytes": param_bytes, "cache_bytes": cache_bytes,
               "tokens_held": held, "prompt_tokens": PROMPT_TOKENS, "decode_steps": DECODE_STEPS}, f, indent=1)
print("saved m8/measured.json", flush=True)
print("MEMORY MEASURE DONE", flush=True)
