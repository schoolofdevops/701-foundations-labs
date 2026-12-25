"""Three seeded top-k runs at two temperatures on the tiny model, with your top_k_keep.

Run from the labs folder:  uv run python m4/compare_runs.py
"""

import importlib.util
from pathlib import Path

import torch

from inferlab import tinylm
from inferlab.loop import generate
from inferlab.sampling import probabilities

spec = importlib.util.spec_from_file_location("m4_optional", Path(__file__).resolve().parent / "optional.py")
mine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mine)

K = 3


def top_k_sampler(temperature, seed):
    g = torch.Generator().manual_seed(seed)

    def choose(logits):
        probs = probabilities(logits, temperature)
        keep = mine.top_k_keep(probs, K)
        kept = probs[keep]
        return keep[int(torch.multinomial(kept / kept.sum(), 1, generator=g))]

    return choose


ids = tinylm.encode("the cat sat on the mat")
print(f"top-k {K}, 10 new tokens, seeds 1 2 3\n")
try:
    for temperature in (0.5, 2.0):
        words, first = set(), None
        print(f"temperature {temperature}")
        for seed in (1, 2, 3):
            r = generate(tinylm.tiny_model_fn(), ids, 10, tinylm.EOS_IDS, choose=top_k_sampler(temperature, seed))
            first = first or r.ids
            words |= set(r.ids)
            print(f"  seed {seed}: {tinylm.decode(r.ids)}")
        again = generate(tinylm.tiny_model_fn(), ids, 10, tinylm.EOS_IDS, choose=top_k_sampler(temperature, 1))
        print(f"  seed 1 again gives the same ids: {again.ids == first}")
        print(f"  different ids used across the three runs: {len(words)}")
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
