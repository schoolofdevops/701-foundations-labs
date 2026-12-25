"""Optional: how long one generation takes with and without the cache as the answer gets longer. This run only; no threshold.

Run from the labs folder:  uv run python m5/growth.py
"""

import time

from inferlab import kvcache, tinylm
from inferlab.loop import generate

prompt = tinylm.encode("the cat sat on the mat")
generate(tinylm.tiny_model_fn(), prompt, 4, ())  # warm-up, so the first row is not slower for loading
print(f"{'new tokens':>10} {'no cache (ms)':>14} {'cache (ms)':>11} {'positions run, no cache':>24} {'with cache':>11}")
for n in (8, 16, 32, 64):
    seen = []

    def plain(ids):
        seen.append(len(ids))
        return tinylm.next_token_logits(ids)

    t = time.perf_counter()
    generate(plain, prompt, n, ())  # no end ids, so every run produces n tokens
    t_plain = (time.perf_counter() - t) * 1000
    fn = kvcache.cached_model_fn()
    t = time.perf_counter()
    generate(fn, prompt, n, ())
    t_cached = (time.perf_counter() - t) * 1000
    print(f"{n:>10} {t_plain:>14.0f} {t_cached:>11.0f} {sum(seen):>24} {sum(fn.processed):>11}")
