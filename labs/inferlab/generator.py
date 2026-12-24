"""Load the course's small text generator and time one streamed request.

Module 4 writes the generation loop by hand. This module only needs to see a
request stream, so it uses the library's own generate() and watches the tokens
arrive.
"""

import time

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from inferlab.models import MODEL_ID, MODEL_REVISION


def fetch() -> str:
    """Download the pinned revision once; later calls find it in the local cache."""
    return snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"],
    )


def load():
    """Return (tokenizer, model). float32 is set on purpose: the library would
    otherwise load the model in the type its configuration names (bfloat16)."""
    path = fetch()
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    model.eval()
    return tokenizer, model


class _Clock:
    """Receives each new token as generate() produces it and notes the time."""

    def __init__(self, tokenizer, start: float) -> None:
        self.tokenizer = tokenizer
        self.start = start
        self.first_content: float | None = None
        self.pieces: list[int] = []
        self._seen_prompt = False

    def put(self, value) -> None:
        if not self._seen_prompt:  # the first call carries the prompt itself
            self._seen_prompt = True
            return
        self.pieces.extend(value.reshape(-1).tolist())
        if self.first_content is None and self.tokenizer.decode(self.pieces).strip():
            self.first_content = time.perf_counter() - self.start

    def end(self) -> None:
        pass


def run_request(tokenizer, model, prompt: str, new_tokens: int) -> dict:
    """Send one chat request and time it.

    The clock starts before the prompt is turned into ids and stops when the
    last token is out. The output length is forced to exactly new_tokens so two
    runs can be compared. Returns times in seconds.
    """
    start = time.perf_counter()
    messages = [{"role": "user", "content": prompt}]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    clock = _Clock(tokenizer, start)
    with torch.inference_mode():
        out = model.generate(
            **ids,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            streamer=clock,
        )
    total = time.perf_counter() - start
    prompt_tokens = ids["input_ids"].shape[1]
    produced = out.shape[1] - prompt_tokens
    return {
        "prompt_tokens": int(prompt_tokens),
        "new_tokens": int(produced),
        "first_content_s": clock.first_content if clock.first_content is not None else total,
        "total_s": total,
        "text": tokenizer.decode(out[0, prompt_tokens:], skip_special_tokens=True),
    }
