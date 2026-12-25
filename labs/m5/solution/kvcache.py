"""A KV cache for the tiny model. Module 5 of Inference from First Principles.

You write three functions: append, offset_mask and kv_bytes_per_token. Everything else is supplied: the cache holder,
attention over stored keys and values, a transformer block that uses the cache, the whole cached forward pass, and a
model function your module 4 loop can call unchanged.

Dimensions: keys and values are (batch, kv_heads, positions, head_dim). The cache holds one (keys, values) pair per layer.
"""

import math

import torch

from inferlab import tinylm
from inferlab.attention import apply_rotary, project_qkv
from inferlab.block import feed_forward, merge_heads, rms_norm


# ---------------------------------------------------------------- yours

def append(stored, new):
    """Add the keys (or values) of the new positions after the stored ones. Returns the longer tensor.

    stored is None when nothing is stored yet, otherwise (batch, kv_heads, T, head_dim).
    new is (batch, kv_heads, n_new, head_dim). Do not change stored or new.
    """
    # TODO: put the new positions after the stored ones along the positions axis; handle the empty cache
    if stored is None:
        return new
    return torch.cat([stored, new], dim=2)


def offset_mask(n_new, n_total):
    """Which stored keys each NEW query must not see. Returns a bool tensor (n_new, n_total), True = hidden.

    The new queries are the LAST n_new of the n_total positions. A query never sees a key that comes after it.
    """
    # TODO: work out the position of each new query among all n_total, then hide every key after it
    first = n_total - n_new
    q_pos = torch.arange(first, n_total)[:, None]
    k_pos = torch.arange(n_total)[None, :]
    return k_pos > q_pos


def kv_bytes_per_token(n_layers, n_kv_heads, head_dim, bytes_per_number):
    """Bytes of keys and values the cache holds for ONE token, summed over every layer."""
    # TODO: count what is stored per token in one layer, then every layer, then bytes
    return 2 * n_layers * n_kv_heads * head_dim * bytes_per_number


# ---------------------------------------------------------------- supplied

class KVCache:
    """One (keys, values) pair per layer. length is how many positions are stored."""

    def __init__(self, n_layers):
        self.layers = [None] * n_layers

    @property
    def length(self):
        return 0 if self.layers[0] is None else self.layers[0][0].shape[2]

    def dims(self):
        """The dimensions of the stored keys in every layer."""
        return [tuple(k.shape) for k, _ in self.layers]

    def payload_bytes(self):
        """Bytes of the stored numbers: keys and values, every layer. No padding, no spare room."""
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in self.layers)


def cached_attention(q, k, v, hidden):
    """q: (batch, heads, n_new, D). k, v: (batch, kv_heads, T, D). hidden: (n_new, T) bool. Several query heads may share one kv head."""
    reps = q.shape[1] // k.shape[1]
    if reps > 1:
        k, v = k.repeat_interleave(reps, dim=1), v.repeat_interleave(reps, dim=1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(hidden, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def cached_block(x, p, stored, start, rotary_start=None):
    """One transformer block over the NEW positions only. Returns (x, (keys, values)) with the new keys and values added."""
    rs = start if rotary_start is None else rotary_start
    h = rms_norm(x, p["norm1"])
    q, k, v = project_qkv(h, p["w_q"], p["w_k"], p["w_v"], p["n_heads"])
    q, k = apply_rotary(q, start=rs), apply_rotary(k, start=rs)  # keys are stored AFTER their position is put in
    k_all = append(None if stored is None else stored[0], k)
    v_all = append(None if stored is None else stored[1], v)
    hidden = offset_mask(q.shape[2], k_all.shape[2])
    x = x + merge_heads(cached_attention(q, k_all, v_all, hidden)) @ p["w_o"]
    x = x + feed_forward(rms_norm(x, p["norm2"]), p["w_up"], p["w_down"])
    return x, (k_all, v_all)


def forward_cached(new_ids, cache, params=tinylm.PARAMS, rotary_start=None):
    """Run only new_ids through the model, using and growing the cache. Returns the logits of the last new position."""
    with torch.inference_mode():
        x = params["embedding"][torch.tensor(new_ids)][None]
        start = cache.length
        for i, block in enumerate(params["blocks"]):
            x, cache.layers[i] = cached_block(x, block, cache.layers[i], start, rotary_start)
        x = rms_norm(x, params["final_norm"])
        return (x @ params["output"])[0, -1]


def cached_model_fn(params=tinylm.PARAMS):
    """A model function for the module 4 loop. It is given the whole id list, as always, but only runs the ids it has not stored.

    model_fn.cache is the cache; model_fn.processed lists how many positions each call really ran.
    """
    cache = KVCache(len(params["blocks"]))

    def model_fn(ids):
        new = ids[cache.length:]
        model_fn.processed.append(len(new))
        return forward_cached(new, cache, params)

    model_fn.cache, model_fn.processed = cache, []
    return model_fn
