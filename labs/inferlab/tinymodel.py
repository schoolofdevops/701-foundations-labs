"""A tiny hand-built model: five tokens, three numbers per token.

It has no training behind it. Its numbers are fixed so that you can work the
whole forward pass by hand. Module 2 of Inference from First Principles.
"""

import torch

VOCAB = ["the", "cat", "sat", "on", "mat"]

# Embedding table: one row of 3 numbers per token id. Shape (5, 3).
EMBEDDING = torch.tensor(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ]
)

# Output weights: turn 3 numbers into one score per token. Shape (3, 5).
OUTPUT = torch.tensor(
    [
        [2.0, 0.0, 1.0, -1.0, 0.0],
        [0.0, 1.0, 1.0, 0.0, 2.0],
        [1.0, 2.0, 0.0, 1.0, 0.0],
    ]
)


def embed(ids):
    """ids: a list of token ids. Returns a tensor with dimensions (1, len(ids), 3)."""
    # TODO: look up the rows of EMBEDDING for these ids; keep a leading dimension of 1 for the batch
    raise NotImplementedError("embed: fill this in")


def to_logits(hidden):
    """hidden: dimensions (1, positions, 3). Returns logits with dimensions (1, positions, 5)."""
    # TODO: multiply hidden by OUTPUT (a matrix multiplication)
    raise NotImplementedError("to_logits: fill this in")


def last_position(logits):
    """Keep only the last position. (1, positions, 5) becomes (5,)."""
    # TODO: select position -1 along dimension 1, and the only batch entry
    raise NotImplementedError("last_position: fill this in")


def softmax(logits):
    """Turn a vector of scores into probabilities that add up to 1."""
    # TODO: exponentiate, then divide by the sum
    raise NotImplementedError("softmax: fill this in")


def greedy(probs):
    """The id of the largest probability."""
    # TODO: the index of the largest value
    raise NotImplementedError("greedy: fill this in")


def draw(probs, u):
    """One draw from the distribution, given u in [0, 1).

    Walk along the ids in order, adding probabilities. Return the first id
    whose running total is larger than u.
    """
    total = 0.0
    for token_id, p in enumerate(probs.tolist()):
        total += p
        if u < total:
            return token_id
    return len(probs) - 1


def forward(ids, u=None):
    """token ids -> logits of the last position -> probabilities -> chosen id.

    Returns (probs, greedy_id, drawn_id). drawn_id is None when u is None.
    Gradients are off: this is inference.
    """
    with torch.inference_mode():
        logits = last_position(to_logits(embed(ids)))
        probs = softmax(logits)
        drawn = None if u is None else draw(probs, u)
        return probs, greedy(probs), drawn
