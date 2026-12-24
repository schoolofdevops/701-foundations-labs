"""Causal self-attention for a small configuration. Module 3 of Inference from First Principles.

You write four functions: attention_scores, apply_causal_mask, attention_weights and weighted_sum.
Everything else in this file is supplied: the example numbers, the projections, the position function
(apply_rotary), the function that joins your four pieces, and the reference you compare with.

Dimensions used everywhere: q, k, v are (batch, heads, positions, head_dim).
"""

import math

import torch
import torch.nn.functional as F

# The worked example of the lesson and the lab: one batch entry, one head, three positions, head_dim 4.
EXAMPLE_Q = torch.tensor([[[[2.0, 0.0, 2.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 2.0, 0.0, 2.0]]]])
EXAMPLE_K = torch.tensor([[[[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]]]])
EXAMPLE_V = torch.tensor([[[[2.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 4.0, 2.0]]]])


# ---------------------------------------------------------------- supplied: projections and position

def project_qkv(x, w_q, w_k, w_v, n_heads):
    """x: (batch, positions, d_model). Returns q, k, v, each (batch, heads, positions, head_dim)."""
    batch, positions, d_model = x.shape
    head_dim = d_model // n_heads

    def split(t):
        return t.reshape(batch, positions, n_heads, head_dim).transpose(1, 2)

    return split(x @ w_q), split(x @ w_k), split(x @ w_v)


def apply_rotary(x, start=0, base=10000.0):
    """Put position information into q or k. x: (batch, heads, positions, head_dim), head_dim even.

    Each pair of numbers is turned by an angle that grows with the position. start is the position of
    the first token in x (0 for a whole prompt). Call it on q and on k, never on v.
    """
    _, _, positions, head_dim = x.shape
    half = head_dim // 2
    pos = torch.arange(start, start + positions, dtype=x.dtype)
    freqs = base ** (-torch.arange(0, half, dtype=x.dtype) / half)
    angles = pos[:, None] * freqs[None, :]
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# ---------------------------------------------------------------- yours: the four steps of attention

def attention_scores(q, k):
    """(batch, heads, T, D) and (batch, heads, T, D) -> (batch, heads, T, T).

    Entry [i, j] is how well query i matches key j, divided by the square root of D.
    """
    # TODO: multiply q by k with its last two axes swapped, then divide by the square root of D
    raise NotImplementedError("attention_scores: fill this in")


def apply_causal_mask(scores):
    """Hide the future. Every score whose key comes after its query becomes -inf. (..., T, T) in and out."""
    # TODO: build a (T, T) mask that is True above the diagonal (torch.triu), then fill those scores with -inf
    raise NotImplementedError("apply_causal_mask: fill this in")


def attention_weights(scores):
    """Softmax along each row, so every row is positive and adds up to 1. (..., T, T) in and out."""
    # TODO: softmax along the last axis (torch.softmax with dim=-1)
    raise NotImplementedError("attention_weights: fill this in")


def weighted_sum(weights, v):
    """(batch, heads, T, T) and (batch, heads, T, D) -> (batch, heads, T, D): mix the values by the weights."""
    # TODO: matrix multiplication of the weights by v
    raise NotImplementedError("weighted_sum: fill this in")


# ---------------------------------------------------------------- supplied: your pieces joined, and the reference

def causal_attention(q, k, v, mask=True):
    """Your four pieces in order. mask=False skips the mask (used only in an optional section)."""
    scores = attention_scores(q, k)
    if mask:
        scores = apply_causal_mask(scores)
    return weighted_sum(attention_weights(scores), v)


def reference_attention(q, k, v):
    """PyTorch's own version, the one you compare with."""
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)
