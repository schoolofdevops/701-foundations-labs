"""One pass of the tiny model over a six-word prompt, and the next-word probabilities it gives.

Run from the labs folder:  uv run python m4/tiny_demo.py
"""

import torch

from inferlab import tinylm

prompt = "the cat sat on the mat"
ids = tinylm.encode(prompt)
print(f"prompt: {prompt}")
print(f"ids:    {ids}  ({len(ids)} tokens)")

logits = tinylm.next_token_logits(ids)
probs = torch.softmax(logits, dim=-1)
print(f"\nOne pass over all {len(ids)} positions gives {len(logits)} scores, one per word. The three largest:")
for i in torch.argsort(probs, descending=True)[:3].tolist():
    print(f"  {tinylm.VOCAB[i]:<7} id {i}   probability {probs[i]:.2f}")
print(f"\nThe largest is the greedy choice: {tinylm.VOCAB[int(torch.argmax(logits))]}")
print(f"The ids that end a reply: {tinylm.EOS_IDS}  ({[tinylm.VOCAB[i] for i in tinylm.EOS_IDS]})")
