"""The capacity worksheet: will a model fit, and how many sequences? Module 8 of Inference from First Principles.

You write six functions. They take a model configuration (a dict read from config.json) and plain numbers, and return
bytes or a yes/no. Nothing here loads weights. Units: bytes everywhere; the scripts print MiB (2^20 bytes) and GiB (2^30).

Four things take memory: the weights, the KV cache, the runtime overhead and the temporary workspace. Headroom is
memory you choose to leave free on top of them.
"""


def head_dim_of(cfg):
    """SUPPLIED. The length of one attention head: named in some configurations, otherwise hidden size / query heads."""
    return cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]


# ---------------------------------------------------------------- yours

def output_head_parameters(cfg):
    """Numbers in the output matrix (the one that turns the last hidden state into one score per vocabulary token).

    Some models reuse the embedding matrix as the output matrix: the configuration says so with tie_word_embeddings.
    Those weights are already counted once, as the embedding. Fields: tie_word_embeddings, vocab_size, hidden_size.
    """
    # TODO: 0 when the output matrix is tied to the embedding, otherwise vocab_size x hidden_size
    if cfg.get("tie_word_embeddings"):
        return 0
    return cfg["vocab_size"] * cfg["hidden_size"]


def kv_cache_bytes(cfg, bytes_per_number, tokens, sequences):
    """Bytes of KV cache for `sequences` sequences that each hold `tokens` tokens (the module 5 formula, from the configuration).

    Fields: num_hidden_layers, num_key_value_heads, head_dim_of(cfg).
    """
    # TODO: bytes per token = 2 x layers x kv heads x head dimension x bytes per number; then tokens, then sequences
    per_token = 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * head_dim_of(cfg) * bytes_per_number
    return per_token * tokens * sequences


def logits_bytes(cfg, positions_kept, bytes_per_number):
    """Bytes of logits (one score per vocabulary token) for each position the runtime keeps. Field: vocab_size."""
    # TODO: positions kept x vocabulary size x bytes per number
    return positions_kept * cfg["vocab_size"] * bytes_per_number


def estimate(cfg, bytes_per_number, tokens, sequences, overhead_bytes, positions_kept=1):
    """The worksheet. Returns a dict of bytes with the keys weights, kv_cache, workspace, overhead and total.

    weights: parameter_count(cfg) numbers, counted once, at bytes_per_number each.
    kv_cache: kv_cache_bytes for all the sequences.
    workspace: the logits of the positions kept (use the same bytes per number as the weights).
    overhead: the figure passed in. total: the four added together.
    """
    # TODO: fill the five entries; the total is the sum of the other four
    parts = {
        "weights": parameter_count(cfg) * bytes_per_number,
        "kv_cache": kv_cache_bytes(cfg, bytes_per_number, tokens, sequences),
        "workspace": logits_bytes(cfg, positions_kept, bytes_per_number),
        "overhead": overhead_bytes,
    }
    parts["total"] = sum(parts.values())
    return parts


def fits(total_bytes, capacity_bytes, headroom):
    """True when the total stays inside the capacity after keeping the fraction `headroom` of it free (0.10 keeps a tenth free)."""
    # TODO: compare the total with the usable part of the capacity
    return total_bytes <= capacity_bytes * (1 - headroom)


def max_sequences(cfg, bytes_per_number, tokens, capacity_bytes, headroom, overhead_bytes, positions_kept=1):
    """The largest whole number of sequences, each holding `tokens` tokens, for which the worksheet still fits.

    0 when even the weights, overhead and workspace do not fit. Use estimate and fits, or the arithmetic behind them.
    """
    # TODO: usable bytes minus everything that does not grow with sequences, divided by the KV cache of one sequence
    fixed = estimate(cfg, bytes_per_number, tokens, 0, overhead_bytes, positions_kept)["total"]
    room = capacity_bytes * (1 - headroom) - fixed
    one = kv_cache_bytes(cfg, bytes_per_number, tokens, 1)
    if room < 0 or one <= 0:
        return 0
    return int(room // one)


# ---------------------------------------------------------------- supplied

def body_parameters(cfg):
    """SUPPLIED. Every weight except the output matrix: the embedding, every layer (attention, feed-forward, two norms) and the final norm.

    Attention has the query, key, value and output matrices; query, key and value carry a bias in the qwen2 family and
    wherever the configuration sets attention_bias. The feed-forward block has three matrices.
    """
    h, layers = cfg["hidden_size"], cfg["num_hidden_layers"]
    q_out = cfg["num_attention_heads"] * head_dim_of(cfg)
    kv_out = cfg["num_key_value_heads"] * head_dim_of(cfg)
    bias = q_out + 2 * kv_out if (cfg.get("model_type") == "qwen2" or cfg.get("attention_bias")) else 0
    attention = h * q_out + 2 * h * kv_out + q_out * h + bias
    feed_forward = 3 * h * cfg["intermediate_size"]
    per_layer = attention + feed_forward + 2 * h
    return cfg["vocab_size"] * h + layers * per_layer + h


def parameter_count(cfg):
    """SUPPLIED. All numbers the model stores, each counted once: body_parameters plus your output_head_parameters."""
    return body_parameters(cfg) + output_head_parameters(cfg)
