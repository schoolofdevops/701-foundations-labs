"""Why the loop must watch every end-of-sequence id: a model that ends its reply with the second one.

Run from the labs folder:  uv run python m4/stop_demo.py
"""

import torch

from inferlab import tinylm
from inferlab.loop import generate

SCRIPT = [1, 2, 9]  # cat, sat, <stop>; if the loop does not stop, the model goes on with "mat"
V = len(tinylm.VOCAB)


def model(ids):
    step = len(ids) - 6
    logits = torch.zeros(V)
    logits[SCRIPT[step] if step < len(SCRIPT) else 4] = 10.0
    return logits


ids = tinylm.encode("the cat sat on the mat")
try:
    for watched in [(8,), (8, 9)]:
        r = generate(model, ids, 8, watched)
        print(f"watching {str(watched):<7} stopped: {r.stop_reason:<6} {len(r.ids)} tokens: {tinylm.decode(r.ids)}")
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
