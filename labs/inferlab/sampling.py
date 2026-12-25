"""Temperature and top-p sampling. Module 4 of Inference from First Principles.

Supplied: probabilities (temperature), the sampler that draws from the kept tokens, and the seed.
You finish ONE function: top_p_keep.
"""

import torch


def probabilities(logits, temperature=1.0):
    """Divide the logits by the temperature, then softmax. Below 1 sharpens the choice, above 1 flattens it."""
    if temperature <= 0:
        raise ValueError("temperature must be above 0; for the single most likely token, use greedy")
    return torch.softmax(logits / temperature, dim=-1)


def top_p_keep(probs, top_p):
    """The ids to sample from: the most likely tokens, in order, until their probabilities add up to top_p.

    The token that carries the running total across top_p is kept too. Returns a list of ids, largest
    probability first. A top_p very close to 0 keeps one token.
    """
    order = torch.argsort(probs, descending=True)
    running = torch.cumsum(probs[order], dim=0)
    # TODO: count how many tokens to keep: those whose running total is still below top_p, plus the one that crosses it
    raise NotImplementedError("top_p_keep: fill this in")
    return order[:count].tolist()


def make_top_p_sampler(temperature, top_p, seed):
    """A choose() function for the loop. Its random numbers come from its own generator, set by seed.

    Make a new sampler with the same seed and it starts the random sequence again: that is "resetting the generator".
    """
    generator = torch.Generator().manual_seed(seed)

    def choose(logits):
        probs = probabilities(logits, temperature)
        keep = top_p_keep(probs, top_p)
        kept = probs[keep]
        pick = torch.multinomial(kept / kept.sum(), 1, generator=generator)
        return keep[int(pick)]

    return choose
