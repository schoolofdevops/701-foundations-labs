"""One transformer block, supplied. Module 3 of Inference from First Principles.

You read this file; you do not write it (an optional section rewrites two of its functions).
The block is: normalize, attention, add back; normalize, feed-forward, add back.
"""

import torch

from inferlab.attention import apply_rotary, causal_attention, project_qkv


def make_params(d_model=8, n_heads=2, d_ff=16, seed=0):
    """Small fixed weights for a one-block configuration."""
    g = torch.Generator().manual_seed(seed)

    def w(*shape):
        return torch.randn(*shape, generator=g) / shape[0] ** 0.5

    return {
        "n_heads": n_heads,
        "norm1": torch.ones(d_model),
        "norm2": torch.ones(d_model),
        "w_q": w(d_model, d_model),
        "w_k": w(d_model, d_model),
        "w_v": w(d_model, d_model),
        "w_o": w(d_model, d_model),
        "w_up": w(d_model, d_ff),
        "w_down": w(d_ff, d_model),
    }


def rms_norm(x, weight, eps=1e-6):
    """Scale each position's vector so its numbers have a root mean square of 1, then apply a learned weight."""
    rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return x / rms * weight


def feed_forward(x, w_up, w_down):
    """Widen each position's vector, keep only the positive numbers (ReLU), narrow it back."""
    return torch.relu(x @ w_up) @ w_down


def merge_heads(t):
    """(batch, heads, positions, head_dim) -> (batch, positions, heads * head_dim)."""
    batch, heads, positions, head_dim = t.shape
    return t.transpose(1, 2).reshape(batch, positions, heads * head_dim)


def transformer_block(x, p, attention=causal_attention, norm=rms_norm, ffn=feed_forward, trace=None):
    """x: (batch, positions, d_model) -> same dimensions. trace, if a list, collects (step, dimensions)."""

    def note(step, t):
        if trace is not None:
            trace.append((step, tuple(t.shape)))

    note("input", x)
    h = norm(x, p["norm1"])
    q, k, v = project_qkv(h, p["w_q"], p["w_k"], p["w_v"], p["n_heads"])
    note("q, k, v", q)
    q, k = apply_rotary(q), apply_rotary(k)
    a = merge_heads(attention(q, k, v)) @ p["w_o"]
    note("attention output", a)
    x = x + a
    note("after residual 1", x)
    h = norm(x, p["norm2"])
    f = ffn(h, p["w_up"], p["w_down"])
    note("feed-forward output", f)
    x = x + f
    note("after residual 2", x)
    return x
