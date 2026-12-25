"""Checks the supplied parts of module 7 before you write anything: the timing helpers and the recorded case."""

import json
import os

import pytest

from inferlab import timing

LABS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_best_time_warms_up_then_repeats():
    calls = []
    seconds = timing.best_time(lambda: calls.append(1), repeats=5, warmup=2)
    if len(calls) != 7:
        _fail("timing: best_time must call the function warmup + repeats times")
    if not (0 <= seconds < 1):
        _fail("timing: best_time must return seconds for one call")


def test_rate_is_amount_per_second():
    if timing.per_second(10, 2) != 5:
        _fail("timing: a rate is the amount divided by the seconds")


def test_missing_machine_file_stops_with_a_message(tmp_path):
    with pytest.raises(SystemExit) as e:
        timing.load_machine(str(tmp_path / "nope.json"))
    if "machine.py" not in str(e.value):
        _fail("timing: the message should name the script to run")


def test_recorded_case_is_complete():
    with open(os.path.join(LABS, "m7", "recorded", "wrong_prediction.json")) as f:
        rec = json.load(f)
    need = {"machine": ("bandwidth_bytes_per_s", "peak_flops"), "projection": ("batch", "d_in", "d_out", "bytes_per_number")}
    for key, fields in need.items():
        if any(x not in rec.get(key, {}) for x in fields):
            _fail(f"recorded: the recorded case has no complete '{key}' section")
    if "measured_flops_per_s" not in rec:
        _fail("recorded: the recorded case has no measurement")
