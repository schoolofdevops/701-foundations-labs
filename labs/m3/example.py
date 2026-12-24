"""Run the worked example (three tokens, head dimension 4) through as many of your four functions as are written.

Run from the labs folder:  uv run python m3/example.py
"""

import torch

from inferlab import attention as a

torch.set_printoptions(precision=4, sci_mode=False)

q, k, v = a.EXAMPLE_Q, a.EXAMPLE_K, a.EXAMPLE_V
steps = [
    ("scores", lambda x: a.attention_scores(q, k)),
    ("masked scores", a.apply_causal_mask),
    ("attention weights", a.attention_weights),
    ("output", lambda x: a.weighted_sum(x, v)),
]

x = None
for name, fn in steps:
    try:
        x = fn(x)
    except NotImplementedError as e:
        print(f"{name}: not written yet ({e})")
        break
    print(f"{name}:")
    print(x[0, 0])
