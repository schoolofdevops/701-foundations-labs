"""Run your greedy loop on the tiny model and show what it chose and why it stopped.

Run from the labs folder:  uv run python m4/loop_demo.py
"""

from inferlab import tinylm
from inferlab.loop import generate

prompt = "the cat sat on the mat"
ids = tinylm.encode(prompt)
try:
    result = generate(tinylm.tiny_model_fn(), ids, 8, tinylm.EOS_IDS)
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")

n = len(result.ids)
print(f"prompt:      {prompt}   ({len(ids)} tokens)")
print(f"chose ids:   {result.ids}")
print(f"words:       {tinylm.decode(result.ids)}")
print(f"stopped:     {result.stop_reason}")
print(f"{n} tokens out = 1 prefill pass + {n - 1} decode steps")
