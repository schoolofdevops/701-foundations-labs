"""The capacity worksheet for the small model: your functions, your inputs from m8/worksheet.json.

Run from the labs folder:  uv run python m8/worksheet.py
Writes m8/estimate.json. The capacity is the memory you decide to give the process, written in m8/worksheet.json.
"""

import json

import _common
from _common import GIB, MIB, mib

c = _common.need_capacity()
cfg = _common.small_model_config()
w = _common.load_json(_common.WORKSHEET, "it comes with the labs.")
missing = [k for k in ("bytes_per_number", "capacity_gib", "headroom", "overhead_mib") if w.get(k) is None]
if missing:
    raise SystemExit(f"m8/worksheet.json: fill in {', '.join(missing)} first (Part 3).")
capacity = int(w["capacity_gib"] * GIB)
overhead = int(w["overhead_mib"] * MIB)
try:
    parts = c.estimate(cfg, w["bytes_per_number"], w["tokens"], w["sequences"], overhead, w["positions_kept"])
    ok = c.fits(parts["total"], capacity, w["headroom"])
    most = c.max_sequences(cfg, w["bytes_per_number"], w["tokens"], capacity, w["headroom"], overhead, w["positions_kept"])
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
print("worksheet for the small model (from its configuration, no weights loaded)")
print(f"inputs: {w['bytes_per_number']} bytes per number, {w['tokens']:,} tokens, {w['sequences']} sequence{'s' if w['sequences'] != 1 else ''}, "
      f"logits of {w['positions_kept']} position{'s' if w['positions_kept'] != 1 else ''}, headroom {w['headroom']:.0%}, overhead guess {w['overhead_mib']:g} MiB")
for name in ("weights", "kv_cache", "workspace", "overhead", "total"):
    print(f"  {name:<10s}{mib(parts[name]):>10} MiB")
print(f"capacity {w['capacity_gib']:g} GiB; keeping {w['headroom']:.0%} free leaves {capacity * (1 - w['headroom']) / GIB:.2f} GiB usable")
print(f"fits: {'yes' if ok else 'no'}")
print(f"most sequences of {w['tokens']:,} tokens that fit: {most}")
with open(_common.ESTIMATE, "w") as f:
    json.dump({"parts_bytes": parts, "worksheet": w}, f, indent=1)
print("saved m8/estimate.json")
