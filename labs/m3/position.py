"""Call the supplied position function and look at what it does. Needs no code from you.

Run from the labs folder:  uv run python m3/position.py
"""

import torch

from inferlab.attention import apply_rotary

torch.set_printoptions(precision=3, sci_mode=False)

# The same vector at four positions: without position information the four rows would be identical.
x = torch.tensor([1.0, 0.0, 0.0, 1.0]).expand(1, 1, 4, 4)
print("the same vector at positions 0 to 3, after apply_rotary:")
print(apply_rotary(x)[0, 0])

# A query and a key, each one position of text, placed at different places. Only the gap should matter.
q = torch.tensor([[[[1.0, 2.0, 0.5, -1.0]]]])
k = torch.tensor([[[[0.5, -1.0, 2.0, 1.0]]]])
print("\nscore of the query at position i against the key at position j:")
for i, j in ((2, 0), (5, 3), (9, 7), (3, 0)):
    score = float((apply_rotary(q, start=i) * apply_rotary(k, start=j)).sum())
    print(f"  i={i} j={j} gap={i - j}  score={score:.4f}")
