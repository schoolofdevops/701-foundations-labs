"""Run the supplied transformer block with your attention and with the reference, and show every step's dimensions.

Run from the labs folder:  uv run python m3/block_demo.py
"""

import torch

from inferlab.attention import causal_attention, reference_attention
from inferlab.block import make_params, transformer_block


def main():
    p = make_params()
    x = torch.randn(1, 5, 8, generator=torch.Generator().manual_seed(1))
    trace = []
    with torch.inference_mode():
        mine = transformer_block(x, p, attention=causal_attention, trace=trace)
        ref = transformer_block(x, p, attention=reference_attention)
    for step, dims in trace:
        print(f"{step:<22}{dims}")
    diff = float((mine - ref).abs().max())
    print(f"block output, your attention against the reference: largest difference {diff:.1e}")
    print("BLOCK MATCH" if torch.allclose(mine, ref, rtol=1e-5, atol=1e-5) else "BLOCK MISMATCH")


if __name__ == "__main__":
    main()
