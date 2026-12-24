"""Optional: your own rms_norm and feed_forward. Compare them with inferlab/block.py."""

import torch


def rms_norm(x, weight, eps=1e-6):
    rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return x / rms * weight


def feed_forward(x, w_up, w_down):
    return torch.relu(x @ w_up) @ w_down
