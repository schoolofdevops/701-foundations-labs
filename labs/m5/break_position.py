"""Optional: start every new token at position 0 instead of its real position, and find the step where the logits stop agreeing.

Run from the labs folder:  uv run python m5/break_position.py
"""

import torch

from inferlab import kvcache, tinylm

prompt = tinylm.encode("the cat sat on the mat")
continuation = tinylm.encode("dog ran to the")
for label, wrong in (("correct start", False), ("start at 0   ", True)):
    cache = kvcache.KVCache(2)
    seq = list(prompt)
    kvcache.forward_cached(prompt, cache)
    first_bad = None
    for i, tok in enumerate(continuation, start=1):
        seq.append(tok)
        got = kvcache.forward_cached([tok], cache, rotary_start=0 if wrong else None)
        same = torch.allclose(got, tinylm.next_token_logits(seq), atol=1e-5, rtol=1e-4)
        if not same and first_bad is None:
            first_bad = i
    print(f"{label}: first decode step that disagrees: {first_bad}")
