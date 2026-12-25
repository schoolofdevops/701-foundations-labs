"""Checks the optional function of module 7."""

import pytest

from inferlab import roofline


def test_time_floor_is_bytes_over_bandwidth():
    if roofline.memory_time_floor(500, 100) != 5:
        pytest.fail("floor: bytes divided by bandwidth gives seconds", pytrace=False)
