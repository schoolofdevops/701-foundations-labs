"""A small classifier: one forward pass, one answer.

This is a stand-in for a real delay classifier. Its weights are random numbers
drawn from a fixed seed, so it needs no download and answers the same way every
time, but it has learned nothing. What it shows is the lifecycle of a request
to a classifier: text in, numbers in the middle, one answer out, no state kept.
"""

import re
import zlib

import torch

LABELS = ("on_time", "delayed", "lost")
SEED = 701
BUCKETS = 256
DIM = 16


def token_ids(text: str) -> list[int]:
    """Split text into lowercase words and map each word to a bucket number.

    crc32 is used instead of Python's hash() because hash() changes between runs.
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [zlib.crc32(w.encode()) % BUCKETS for w in words]


class DelayClassifier(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.EmbeddingBag(BUCKETS, DIM, mode="mean")
        self.hidden = torch.nn.Linear(DIM, DIM)
        self.out = torch.nn.Linear(DIM, len(LABELS))
        g = torch.Generator().manual_seed(SEED)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids, offsets)
        x = torch.relu(self.hidden(x))
        return self.out(x)  # logits: one number per label


def build() -> DelayClassifier:
    model = DelayClassifier()
    model.eval()
    return model


def classify(model: DelayClassifier, text: str) -> dict[str, float]:
    """Return the probability of each label for one text."""
    ids = token_ids(text) or [0]
    with torch.inference_mode():
        logits = model(torch.tensor(ids), torch.tensor([0]))
        probs = torch.softmax(logits, dim=-1)[0]
    return {label: float(p) for label, p in zip(LABELS, probs)}
