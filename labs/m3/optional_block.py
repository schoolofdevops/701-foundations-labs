"""Optional: write rms_norm and feed_forward yourself. Compare them with the supplied ones in inferlab/block.py."""

import torch


def rms_norm(x, weight, eps=1e-6):
    """Scale each position's vector so the root mean square of its numbers is 1, then multiply by weight.

    x: (batch, positions, d_model). weight: (d_model,).
    """
    # TODO: mean of the squares along the last axis (keep that axis), add eps, square root, divide x by it, times weight
    raise NotImplementedError("rms_norm: fill this in")


def feed_forward(x, w_up, w_down):
    """Widen with w_up, keep only the positive numbers (torch.relu), narrow back with w_down."""
    # TODO: two matrix multiplications with a relu between them
    raise NotImplementedError("feed_forward: fill this in")
