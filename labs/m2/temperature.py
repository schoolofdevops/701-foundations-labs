"""Divide the logits by a temperature, then apply softmax. Print the probabilities."""

import torch

from inferlab import tinymodel as tm

logits = torch.tensor([1.0, 3.0, 1.0, 1.0, 2.0])
for temperature in (0.5, 1.0, 2.0):
    probs = tm.softmax(logits / temperature)
    print(f"T={temperature:<4}", [round(p, 4) for p in probs.tolist()], "largest:", round(float(probs.max()), 4))
