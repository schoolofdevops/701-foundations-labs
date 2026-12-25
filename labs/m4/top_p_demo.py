"""Temperature and top-p on five fixed logits, with your top_p_keep.

Run from the labs folder:  uv run python m4/top_p_demo.py
"""

import torch

from inferlab.sampling import probabilities, top_p_keep

logits = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0])
probs = probabilities(logits)
print("logits:        ", logits.tolist())
print("probabilities: ", [round(p, 2) for p in probs.tolist()], f"(add up to {float(probs.sum()):.2f})")

print("\ntemperature moves probability to the top or spreads it out:")
for t in (0.5, 1.0, 2.0):
    print(f"  temperature {t}: largest probability {float(probabilities(logits, t).max()):.2f}")

print("\nids kept by top_p:")
try:
    for p in (0.5, 0.8, 0.9, 1.0):
        print(f"  top_p {p}: {top_p_keep(probs, p)}")
except NotImplementedError as e:
    print(f"  not written yet: {e}")
