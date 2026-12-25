"""Count how many positions each pass of your loop processes. Four new tokens after a six-token prompt.

Run from the labs folder:  uv run python m4/passes.py
"""

from inferlab import tinylm
from inferlab.loop import Counted, generate

ids = tinylm.encode("the cat sat on the mat")
model = Counted(tinylm.tiny_model_fn())
try:
    result = generate(model, ids, 4, tinylm.EOS_IDS)
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")

for k, positions in enumerate(model.positions, start=1):
    kind = "prefill     " if k == 1 else f"decode step {k - 1}"
    print(f"pass {k} ({kind}): {positions} positions")
print(f"tokens out: {len(result.ids)}   passes: {len(model.positions)}")
print(f"positions processed in all: {' + '.join(map(str, model.positions))} = {sum(model.positions)}")
new = len(ids) + len(model.positions) - 1
print(f"positions that were new: {len(ids)} + {' + '.join(['1'] * (len(model.positions) - 1))} = {new}")
