"""Compare your causal attention with PyTorch's reference at several sequence lengths.

Run from the labs folder:  uv run python m3/compare.py
Inputs are fixed (seed 0), so the table is the same on every run.
"""

import torch

from inferlab.attention import causal_attention, reference_attention

TOLERANCE = 1e-5  # absolute and relative, float32
HEADS, HEAD_DIM = 2, 4


def main():
    g = torch.Generator().manual_seed(0)
    print("positions  largest difference  within 1e-5")
    ok = True
    with torch.inference_mode():
        for t in (1, 2, 3, 5, 8, 16, 33):
            q, k, v = (torch.randn(1, HEADS, t, HEAD_DIM, generator=g) for _ in range(3))
            mine, ref = causal_attention(q, k, v), reference_attention(q, k, v)
            diff = float((mine - ref).abs().max())
            good = torch.allclose(mine, ref, rtol=TOLERANCE, atol=TOLERANCE)
            ok = ok and good
            print(f"{t:>9}  {diff:>18.2e}  {'yes' if good else 'NO'}")
    print("MATCH at every length" if ok else "MISMATCH: see the rows marked NO")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
