"""Operations, bytes and the ceiling they set. Module 7 of Inference from First Principles. FINISHED version.

Units: bandwidth is bytes per second, a compute rate is operations per second (plain numbers).
The projection is  y = x W  with x of dimensions (batch, d_in) and W of dimensions (d_in, d_out).
"""


def matmul_flops(batch, d_in, d_out):
    return 2 * batch * d_in * d_out


def matmul_bytes(batch, d_in, d_out, bytes_per_number):
    weights = d_in * d_out
    inputs = batch * d_in
    outputs = batch * d_out
    return (weights + inputs + outputs) * bytes_per_number


def arithmetic_intensity(flops, nbytes):
    return flops / nbytes


def attainable_rate(intensity, bandwidth, peak):
    return min(peak, intensity * bandwidth)


def limiting_resource(intensity, bandwidth, peak):
    return "memory bandwidth" if intensity * bandwidth < peak else "compute"


def memory_time_floor(nbytes, bandwidth):
    return nbytes / bandwidth
