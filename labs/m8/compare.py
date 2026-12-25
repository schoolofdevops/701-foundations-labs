"""Set the worksheet's estimate beside the measurement. Reads m8/estimate.json and m8/measured.json.

Run from the labs folder:  uv run python m8/compare.py
With the word "recorded" after it, the measurement is read from m8/recorded/measured.json (an instructor measurement
made while the course was built) instead of your own m8/measured.json.
Positive in the last column means the estimate is above the measurement. Nothing here judges the size of a difference.
"""

import sys

import _common
from _common import mib

est = _common.load_json(_common.ESTIMATE, "run  uv run python m8/worksheet.py  first (Part 3).")["parts_bytes"]
if sys.argv[1:] == ["recorded"]:
    got = _common.load_json("m8/recorded/measured.json", "it comes with the labs.")
    print("measurement: the RECORDED instructor measurement, not yours")
else:
    got = _common.load_json(_common.MEASURED, "run  uv run python m8/measure_memory.py  first (Part 4).")
s = got["stages"]
before, loaded, held = s["before loading"], s["after loading"], s["with the cache held"]
rows = [
    ("before any weights (overhead guess)", est["overhead"], before["current"]),
    ("loading the weights", est["weights"], loaded["current"] - before["current"]),
    ("cache and workspace added", est["kv_cache"] + est["workspace"], held["current"] - loaded["current"]),
    ("current, cache held (total)", est["total"], held["current"]),
]
print(f"{'':<38s}{'estimate MiB':>14s}{'measured MiB':>14s}{'estimate - measured':>21s}")
for name, e, m in rows:
    print(f"{name:<38s}{mib(e):>14s}{mib(m):>14s}{mib(e - m):>21s}")
print(f"{'peak since start (worksheet: total)':<38s}{mib(est['total']):>14s}{mib(held['peak']):>14s}{mib(est['total'] - held['peak']):>21s}")
print(f"current and peak, cache held: {mib(held['current'])} MiB and {mib(held['peak'])} MiB; measured as {got['method']}")
print(f"tensors counted directly: parameters {mib(got['parameter_bytes'])} MiB, cache {mib(got['cache_bytes'])} MiB for {got['tokens_held']:,} tokens")
