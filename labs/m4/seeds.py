"""Seeded top-p sampling in your loop: the same seed repeats, another seed does not.

Run from the labs folder:  uv run python m4/seeds.py
"""

from inferlab import tinylm
from inferlab.loop import generate
from inferlab.sampling import make_top_p_sampler

ids = tinylm.encode("the cat sat on the mat")
greedy = generate(tinylm.tiny_model_fn(), ids, 8, tinylm.EOS_IDS)
print(f"greedy:          {tinylm.decode(greedy.ids)}")

runs = {}
for label, seed in [("seed 5, first", 5), ("seed 5, again", 5), ("seed 6", 6)]:
    sampler = make_top_p_sampler(temperature=1.0, top_p=0.9, seed=seed)
    try:
        runs[label] = generate(tinylm.tiny_model_fn(), ids, 8, tinylm.EOS_IDS, choose=sampler).ids
    except NotImplementedError as e:
        raise SystemExit(f"not written yet: {e}")
    print(f"{label + ':':<16} {tinylm.decode(runs[label])}")

print(f"\nsame seed, same ids:  {runs['seed 5, first'] == runs['seed 5, again']}")
print(f"other seed, other ids: {runs['seed 5, first'] != runs['seed 6']}")
