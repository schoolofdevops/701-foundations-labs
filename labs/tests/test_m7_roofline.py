"""Checks the five functions you write in inferlab/roofline.py against real tensors and a plain count.
A failure names the check, never the expected number."""

import pytest
import torch

from inferlab import roofline

SHAPES = [(1, 4, 6), (3, 8, 2), (5, 16, 16)]


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def test_flops_equal_a_plain_count_of_multiplications_and_additions():
    for batch, d_in, d_out in SHAPES:
        counted = 0
        for _row in range(batch):
            for _col in range(d_out):
                for _k in range(d_in):
                    counted += 1  # one multiplication
                    counted += 1  # one addition into the running sum
        if roofline.matmul_flops(batch, d_in, d_out) != counted:
            _fail(f"flops: for batch {batch}, {d_in} x {d_out} your count is not one multiplication and one addition per weight per row")


def test_bytes_equal_the_size_of_the_three_real_tensors():
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for batch, d_in, d_out in SHAPES:
            x, w = torch.zeros(batch, d_in, dtype=dtype), torch.zeros(d_in, d_out, dtype=dtype)
            y = x @ w
            real = sum(t.numel() * t.element_size() for t in (x, w, y))
            if roofline.matmul_bytes(batch, d_in, d_out, x.element_size()) != real:
                _fail(f"bytes: for {dtype}, batch {batch}, {d_in} x {d_out} your total is not the size of the weights, inputs and outputs")


def test_intensity_is_operations_per_byte():
    if roofline.arithmetic_intensity(600, 200) != 3:
        _fail("intensity: operations divided by bytes")


def test_ceiling_is_the_smaller_of_the_two_limits():
    bw, peak = 10.0, 100.0
    if roofline.attainable_rate(2, bw, peak) != 20:
        _fail("ceiling: at a low intensity the memory limit (intensity x bandwidth) must set the ceiling")
    if roofline.attainable_rate(50, bw, peak) != 100:
        _fail("ceiling: at a high intensity the compute rate must set the ceiling")


def test_limiting_resource_names_the_smaller_limit():
    bw, peak = 10.0, 100.0
    if roofline.limiting_resource(2, bw, peak) != "memory bandwidth":
        _fail("limit: a low intensity is limited by memory bandwidth (return the words 'memory bandwidth')")
    if roofline.limiting_resource(50, bw, peak) != "compute":
        _fail("limit: a high intensity is limited by compute (return the word 'compute')")
