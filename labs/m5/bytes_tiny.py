"""Count the bytes the tiny model's cache holds, by your formula and by looking at the stored tensors.

Run from the labs folder:  uv run python m5/bytes_tiny.py
"""

from inferlab import kvcache, tinylm

cache = kvcache.KVCache(len(tinylm.PARAMS["blocks"]))
try:
    kvcache.forward_cached(tinylm.encode("the cat sat on the mat"), cache)
    k = cache.layers[0][0]
    layers, kv_heads, head_dim, nbytes = len(cache.layers), k.shape[1], k.shape[3], k.element_size()
    per_token = kvcache.kv_bytes_per_token(layers, kv_heads, head_dim, nbytes)
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")

print(f"layers {layers}, kv heads {kv_heads}, head dimension {head_dim}, bytes per number {nbytes}")
print(f"your formula: {per_token} bytes per token")
print(f"stored now: {cache.length} tokens, {cache.payload_bytes()} bytes, so {cache.payload_bytes() // cache.length} bytes per token")
print(f"formula x tokens equals what is stored: {per_token * cache.length == cache.payload_bytes()}")
print(f"if the same model shared one kv head: {kvcache.kv_bytes_per_token(layers, 1, head_dim, nbytes)} bytes per token")
