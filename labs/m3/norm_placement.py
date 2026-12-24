"""Deep Dive: normalize before each step (pre-norm) or after it (post-norm), in a stack of 16 blocks.

Run from the labs folder:  uv run python m3/norm_placement.py
Gradients are on here on purpose: this is a training-time question. It prints, for each placement,
how large the gradient is at the weights of the first block and of the last block, for the same loss.
"""

import torch

from inferlab.attention import apply_rotary, project_qkv, reference_attention
from inferlab.block import feed_forward, make_params, merge_heads, rms_norm

DEPTH = 16


def block(x, p, pre):
    def attn(h):
        q, k, v = project_qkv(h, p["w_q"], p["w_k"], p["w_v"], p["n_heads"])
        return merge_heads(reference_attention(apply_rotary(q), apply_rotary(k), v)) @ p["w_o"]

    def ffn(h):
        return feed_forward(h, p["w_up"], p["w_down"])

    if pre:
        x = x + attn(rms_norm(x, p["norm1"]))
        return x + ffn(rms_norm(x, p["norm2"]))
    x = rms_norm(x + attn(x), p["norm1"])
    return rms_norm(x + ffn(x), p["norm2"])


def run(pre):
    layers = [make_params(seed=i) for i in range(DEPTH)]
    for p in layers:
        for name in ("w_o", "w_down"):
            p[name].requires_grad_(True)
    x = torch.randn(1, 6, 8, generator=torch.Generator().manual_seed(1))
    out = x
    for p in layers:
        out = block(out, p, pre)
    (out[:, -1] * torch.arange(1.0, 9.0)).sum().backward()
    return [float(p["w_o"].grad.norm()) for p in layers]


for pre in (False, True):
    g = run(pre)
    print(f"{'pre-norm ' if pre else 'post-norm'}  gradient at w_o of block 1: {g[0]:.4f}   of block {DEPTH}: {g[-1]:.4f}   ratio last/first: {g[-1] / g[0]:.2f}")
