"""Supplied: connect your loop to the course's small model. Module 4 of Inference from First Principles.

The loop wants a function from a list of token ids to the logits of the next token. This file builds it
from the real model, and builds the chat prompt from the tokenizer's chat template.

The real model call keeps no cache (use_cache=False): every call runs the whole sequence, as your loop does.
It asks for the logits of the last position only (logits_to_keep=1), which is all the loop reads.
"""

import torch
from huggingface_hub.utils import disable_progress_bars
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from inferlab import generator

disable_progress_bars()
hf_logging.disable_progress_bar()


def load_tokenizer():
    """Only the tokenizer: a few hundred KiB, no model weights."""
    return AutoTokenizer.from_pretrained(generator.fetch())


def chat_text(tokenizer, user_text):
    """The text the model actually receives: the chat template wraps your message in role markers."""
    messages = [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def chat_ids(tokenizer, user_text):
    """The token ids of the chat prompt, as a plain list."""
    messages = [{"role": "user", "content": user_text}]
    encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True)
    return list(encoded["input_ids"])


def eos_ids_of(model):
    """Every id that ends a reply, read from the model's own generation settings."""
    eos = model.generation_config.eos_token_id
    return tuple(eos) if isinstance(eos, (list, tuple)) else (int(eos),)


def load_real():
    """Return (tokenizer, model, model_fn, eos_ids). Loads the weights: this is the slow step."""
    tokenizer, model = generator.load()

    def model_fn(ids):
        with torch.inference_mode():
            out = model(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1)
        return out.logits[0, -1]

    return tokenizer, model, model_fn, eos_ids_of(model)
