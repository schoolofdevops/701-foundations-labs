"""Deep Dive: rotary position embedding for two positions, worked with the smallest possible head (head_dim 2).

Run from the labs folder:  uv run python m3/rope_by_hand.py
One pair of numbers is one clock hand. With head_dim 2 there is one pair, and its angle is the position in radians.
"""

import math

import torch

from inferlab.attention import apply_rotary

q = [1.0, 0.0]
k = [1.0, 0.0]


def turn(vec, angle):
    c, s = math.cos(angle), math.sin(angle)
    return [vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c]


print("by hand: turn [1, 0] by an angle equal to its position")
for pos in (0, 1):
    a, b = turn(q, pos)
    print(f"  position {pos}: angle {pos} rad -> [{a:.4f}, {b:.4f}]")

print("\nscore = dot product of the turned query and the turned key")
for qi, kj in ((1, 0), (3, 2), (2, 0)):
    qa, ka = turn(q, qi), turn(k, kj)
    print(f"  query at {qi}, key at {kj}, gap {qi - kj}: {qa[0] * ka[0] + qa[1] * ka[1]:.4f}   (cos of the gap = {math.cos(qi - kj):.4f})")

print("\nsupplied apply_rotary on the same two positions (head_dim 2 as a 1 x 1 x 2 x 2 tensor)")
x = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
print(apply_rotary(x)[0, 0])

print("\nhead_dim 4 has two pairs, so two clock hands that move at different speeds (angle per position):")
half = 2
print([round(10000.0 ** (-i / half), 4) for i in range(half)])
