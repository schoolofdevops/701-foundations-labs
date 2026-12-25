"""The generation loop. Module 4 of Inference from First Principles.

You write generate (a loop that picks one token at a time and knows when to stop) and stream_text.
Supplied: the result type, greedy, and a counter that records how many positions each pass processes.

The loop takes any function that maps a list of token ids to the logits of the next token. That
function is the model: a tiny one in the tests, the real one in the last part of the lab.

This loop has no KV cache. Every step hands the model the WHOLE list again. Module 5 removes that cost.
"""

from dataclasses import dataclass

import torch


@dataclass
class GenResult:
    ids: list  # every token the model chose, including the end-of-sequence id when that is what stopped it
    stop_reason: str  # "eos" when an end-of-sequence id was chosen, "length" when max_new_tokens was reached


def greedy(logits):
    """The id of the largest logit."""
    return int(torch.argmax(logits))


class Counted:
    """Wrap a model function and record how many positions each call received."""

    def __init__(self, model_fn):
        self.model_fn = model_fn
        self.positions = []

    def __call__(self, ids):
        self.positions.append(len(ids))
        return self.model_fn(ids)


# ---------------------------------------------------------------- yours

def generate(model_fn, prompt_ids, max_new_tokens, eos_ids, choose=greedy, on_token=None):
    """Generate up to max_new_tokens tokens after prompt_ids and return a GenResult.

    Each step: call model_fn on the whole sequence so far, choose one id from the logits, add it to the sequence.
    Stop at once when the chosen id is in eos_ids (stop_reason "eos"; the id is the last of ids), and
    when max_new_tokens tokens have been chosen (stop_reason "length").
    prompt_ids must not be changed.
    """
    sequence = list(prompt_ids)
    chosen = []
    for _ in range(max_new_tokens):
        logits = model_fn(sequence)
        token = int(choose(logits))
        chosen.append(token)
        sequence.append(token)
        if token in eos_ids:
            return GenResult(chosen, "eos")
        if on_token is not None:
            on_token(token)
    return GenResult(chosen, "length")


def stream_text(model_fn, prompt_ids, max_new_tokens, eos_ids, buffer, emit, choose=greedy):
    """Run generate and call emit(text) with each piece of finished text as soon as it is ready. Returns the GenResult."""

    def on_token(token):
        piece = buffer.push(token)
        if piece:
            emit(piece)

    result = generate(model_fn, prompt_ids, max_new_tokens, eos_ids, choose=choose, on_token=on_token)
    tail = buffer.flush()
    if tail:
        emit(tail)
    return result
