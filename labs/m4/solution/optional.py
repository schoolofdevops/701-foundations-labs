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
    if stop in text:
        return text[: text.index(stop)], "", True
    for size in range(min(len(stop) - 1, len(text)), 0, -1):
        if text.endswith(stop[:size]):
            return text[:-size], text[-size:], False
    return text, "", False


def top_k_keep(probs, k):
    """The ids of the k largest probabilities, largest first. If k is larger than the vocabulary, all of them."""
    return torch.topk(probs, min(k, len(probs))).indices.tolist()
