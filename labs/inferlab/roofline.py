"""Operations, bytes and the ceiling they set. Module 7 of Inference from First Principles.

You write five functions. Each takes plain numbers and returns a plain number or a word. Nothing here touches a model.
Units: bandwidth is bytes per second, a compute rate is operations per second (both as plain numbers, not GB or GFLOP).
The projection is  y = x W  with x of dimensions (batch, d_in) and W of dimensions (d_in, d_out).
"""


# ---------------------------------------------------------------- yours

def matmul_flops(batch, d_in, d_out):
    """Operations in y = x W: for every one of the batch rows and every one of the d_in x d_out weights,
    one multiplication and one addition."""
    # TODO: count the multiplications and additions
    raise NotImplementedError("matmul_flops: fill this in")


def matmul_bytes(batch, d_in, d_out, bytes_per_number):
    """Bytes that must move for y = x W: the weights W are read, the inputs x are read, the outputs y are written."""
    # TODO: add the three tensors, then multiply by the bytes per number
    raise NotImplementedError("matmul_bytes: fill this in")


def arithmetic_intensity(flops, nbytes):
    """Operations done for each byte moved."""
    # TODO: one division
    raise NotImplementedError("arithmetic_intensity: fill this in")


def attainable_rate(intensity, bandwidth, peak):
    """The ceiling, in operations per second: the most this machine can do at this intensity.
    bandwidth: bytes per second the memory delivers. peak: operations per second the processor can do."""
    # TODO: the smaller of two limits: what the memory can feed at this intensity, and what the processor can do
    raise NotImplementedError("attainable_rate: fill this in")


def limiting_resource(intensity, bandwidth, peak):
    """Which resource sets the ceiling at this intensity: the string "memory bandwidth" or the string "compute"."""
    # TODO: whichever of the two limits in attainable_rate is the smaller one
    raise NotImplementedError("limiting_resource: fill this in")


def memory_time_floor(nbytes, bandwidth):
    """Optional section. The least time, in seconds, that moving nbytes can take at this bandwidth."""
    # TODO: one division
    raise NotImplementedError("memory_time_floor: fill this in")
