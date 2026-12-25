"""Check the cached loop against the uncached model: the logits of the last position after prefill and after every decode step.

Tolerance: absolute 1e-5 and relative 1e-4 (torch.allclose). Run from the labs folder:  uv run python m5/compare.py
"""

import torch

from inferlab import kvcache, tinylm

ATOL, RTOL = 1e-5, 1e-4
prompt = tinylm.encode("the cat sat on the mat")
continuation = tinylm.encode("dog ran to the")  # fixed: the same tokens are fed to both loops

cache = kvcache.KVCache(len(tinylm.PARAMS["blocks"]))
seq = list(prompt)
try:
    rows = []
    got = kvcache.forward_cached(prompt, cache)
    rows.append(("prefill", len(seq), got, tinylm.next_token_logits(seq)))
    for i, tok in enumerate(continuation, start=1):
        seq.append(tok)
        got = kvcache.forward_cached([tok], cache)
        rows.append((f"decode {i}", len(seq), got, tinylm.next_token_logits(seq)))
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")

ok = True
for name, n, got, want in rows:
    same = torch.allclose(got, want, atol=ATOL, rtol=RTOL)
    ok &= same
    print(f"{name:9} positions in cache {n}  largest difference {(got - want).abs().max():.1e}  within tolerance: {same}")
print(f"all {len(rows)} passes agree with the uncached model: {ok}")
