"""Run your loop on the course's small model: a streamed greedy reply.

Run from the labs folder:  uv run python m4/real_run.py
With --compare it also checks the reply against the library's own generate and runs a seeded top-p reply twice:
  uv run python m4/real_run.py --compare
The model loads in float32 and the loop keeps no cache, so every step runs the whole sequence again.
The first run can take several minutes on a machine with little free memory.
"""

import sys
import time

import torch

from inferlab import adapter
from inferlab.loop import Counted, generate, stream_text
from inferlab.sampling import make_top_p_sampler
from inferlab.textbuffer import TextBuffer

NEW_TOKENS = 12

t0 = time.perf_counter()
tokenizer, model, model_fn, eos_ids = adapter.load_real()
print(f"model loaded in {time.perf_counter() - t0:.0f} s; end-of-sequence ids {list(eos_ids)}", flush=True)

prompt_ids = adapter.chat_ids(tokenizer, "Name three uses of a cache, in one short sentence.")
print(f"prompt: {len(prompt_ids)} tokens, up to {NEW_TOKENS} new tokens, greedy\n", flush=True)

decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
counted = Counted(model_fn)
stamps = []
start = time.perf_counter()


def emit(piece):
    stamps.append(time.perf_counter() - start)
    sys.stdout.write(piece)
    sys.stdout.flush()


try:
    result = stream_text(counted, prompt_ids, NEW_TOKENS, eos_ids, TextBuffer(decode), emit)
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
total = time.perf_counter() - start
n = len(result.ids)
print(f"\n\n{n} tokens out, stopped by {result.stop_reason}: 1 prefill pass + {n - 1} decode steps", flush=True)
print(f"positions per pass: {counted.positions}", flush=True)
if n > 1 and stamps:
    print(f"time to first text {stamps[0]:.1f} s; average gap between later tokens {(total - stamps[0]) / (n - 1):.1f} s (this run only, no cache)", flush=True)

if "--compare" not in sys.argv:
    print("REAL RUN DONE", flush=True)
    raise SystemExit(0)

# The library's own generate keeps a cache. It should choose the same tokens, once the extras
# this model's saved settings switch on are switched off: sampling, and a repetition penalty of 1.1
# that lowers the score of tokens already used. Your loop is plain greedy, so the comparison is too.
with torch.inference_mode():
    out = model.generate(torch.tensor([prompt_ids]), max_new_tokens=NEW_TOKENS, do_sample=False,
                         temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)
library = out[0, len(prompt_ids):].tolist()
print(f"\nsame ids as the library's generate: {library == result.ids}", flush=True)
if library != result.ids:
    first = next((i for i, (a, b) in enumerate(zip(library, result.ids)) if a != b), min(len(library), len(result.ids)))
    print(f"  first difference at token {first}", flush=True)

# Seeded top-p, twice.
texts = []
for run in (1, 2):
    sampler = make_top_p_sampler(temperature=0.8, top_p=0.9, seed=42)
    r = generate(model_fn, prompt_ids, 8, eos_ids, choose=sampler)
    texts.append(r.ids)
    print(f"seeded run {run}: {decode(r.ids)!r}", flush=True)
print(f"same seed, same ids: {texts[0] == texts[1]}", flush=True)
print("REAL COMPARE DONE", flush=True)
