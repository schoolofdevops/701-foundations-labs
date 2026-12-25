"""Count the positions each pass runs, without and with the cache. Same prompt (6 tokens), same four new tokens.

Run from the labs folder:  uv run python m5/passes.py
"""

from inferlab import kvcache, tinylm
from inferlab.loop import Counted, generate

ids = tinylm.encode("the cat sat on the mat")

plain = Counted(tinylm.tiny_model_fn())
try:
    a = generate(plain, ids, 4, tinylm.EOS_IDS)
    cached = kvcache.cached_model_fn()
    b = generate(cached, ids, 4, tinylm.EOS_IDS)
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")

print(f"no cache:   {' + '.join(map(str, plain.positions))} = {sum(plain.positions)} positions run")
print(f"with cache: {' + '.join(map(str, cached.processed))} = {sum(cached.processed)} positions run")
print(f"same tokens chosen: {a.ids == b.ids}")
print(f"positions held in the cache at the end: {cached.cache.length}")
