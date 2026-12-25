"""A tiny language model with fixed random weights. Module 4 of Inference from First Principles.

It is built from the transformer block of module 3, so it calls YOUR attention. It has no training behind
it: its words mean nothing. Its job is to be a model you can run in milliseconds, with a fixed answer for a
fixed input, so a test can check the loop around it.

The model is one function: a list of token ids in, the scores (logits) for the next token out.
"""

import torch

from inferlab import attention as at
from inferlab.block import make_params, rms_norm, transformer_block

WORDS = ["the", "cat", "sat", "on", "mat", "dog", "ran", "to"]
VOCAB = WORDS + ["<end>", "<stop>"]
EOS_IDS = (8, 9)  # two ids that end a reply, as the real model has two
D_MODEL, N_HEADS, D_FF, N_LAYERS = 8, 2, 16, 2


def encode(text):
    """'the cat sat' -> [0, 1, 2]"""
    return [VOCAB.index(w) for w in text.split()]


def decode(ids):
    """[0, 1, 2] -> 'the cat sat'"""
    return " ".join(VOCAB[i] for i in ids)


def build(seed=24):
    """Fixed weights: an embedding table, two blocks, a final normalization, an output matrix."""
    g = torch.Generator().manual_seed(seed)
    return {
        "embedding": torch.randn(len(VOCAB), D_MODEL, generator=g),
        "blocks": [make_params(D_MODEL, N_HEADS, D_FF, seed=seed + 1 + i) for i in range(N_LAYERS)],
        "final_norm": torch.ones(D_MODEL),
        "output": torch.randn(D_MODEL, len(VOCAB), generator=g) / D_MODEL**0.5,
    }


PARAMS = build()


def next_token_logits(ids, params=PARAMS, attention=None):
    """The scores for the next token, one per word in the vocabulary. Runs the WHOLE list of ids.

    attention=None means your causal_attention from inferlab/attention.py, looked up at call time.
    """
    attention = attention or at.causal_attention
    with torch.inference_mode():
        x = params["embedding"][torch.tensor(ids)][None]  # (1, positions, D_MODEL)
        for block in params["blocks"]:
            x = transformer_block(x, block, attention=attention)
        x = rms_norm(x, params["final_norm"])
        return (x @ params["output"])[0, -1]


def tiny_model_fn(attention=None):
    """The model as the loop wants it: a function from a list of ids to the logits of the next token."""

    def model_fn(ids):
        return next_token_logits(ids, attention=attention)

    return model_fn
