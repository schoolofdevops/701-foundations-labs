"""Optional sections of module 4. You write two small functions here.

hold_back  - for the stop-string section: decide how much of the text is safe to show.
top_k_keep - for the top-k section: keep the k most likely ids.
"""

import torch


def hold_back(text, stop):
    """Split the text so far at a stop string.

    Returns (safe, held, hit):
      safe - text that cannot be part of the stop string and can be shown now
      held  - the end of the text that might be the start of the stop string, kept back until the next token
      hit   - True when the whole stop string is in the text; safe is then the text before it, and held is ""
    """
    # TODO: if stop is in text, cut there. Otherwise find the longest end of text that is the beginning of stop.
    raise NotImplementedError("hold_back: fill this in")


def top_k_keep(probs, k):
    """The ids of the k largest probabilities, largest first. If k is larger than the vocabulary, all of them."""
    # TODO: torch.topk gives the k largest values and their ids
    raise NotImplementedError("top_k_keep: fill this in")
