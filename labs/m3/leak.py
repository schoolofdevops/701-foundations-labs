"""Optional: switch the mask off and measure the leak. Needs your four attention functions finished.

Run from the labs folder:  uv run python m3/leak.py
Two measurements, with the mask on and with the mask off:
  1. the largest difference from the reference (the comparison of the core lab)
  2. how much the output of position 0 changes when only the token at position 3 changes
"""

import torch

from inferlab.attention import causal_attention, reference_attention


def main():
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 2, 5, 4, generator=g) for _ in range(3))
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 3], v2[:, :, 3] = torch.randn(1, 2, 4, generator=g), torch.randn(1, 2, 4, generator=g)
    ref = reference_attention(q, k, v)
    print("mask   difference from reference   output of position 0 moves when token 3 changes")
    with torch.inference_mode():
        for on in (True, False):
            base = causal_attention(q, k, v, mask=on)
            changed = causal_attention(q, k2, v2, mask=on)
            diff = float((base - ref).abs().max())
            moved = float((base[:, :, 0] - changed[:, :, 0]).abs().max())
            print(f"{'on ' if on else 'off'}    {diff:>24.2e}   {moved:>24.2e}")


if __name__ == "__main__":
    main()
