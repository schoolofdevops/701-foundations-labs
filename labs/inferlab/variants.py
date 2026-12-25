"""Reading a model configuration: which assumptions of the dense KV formula hold. Module 6 of Inference from First Principles.

You write five functions, each from the fields of a configuration (a dict read from config.json).
Nothing here loads weights. The rest of the module (the field readers and scripts under m6/) is supplied.
Units: "numbers" are stored values; bytes = numbers x bytes_per_number.
"""


def head_dim_of(cfg):
    """SUPPLIED. Some configurations name the head dimension; many do not, and the usual rule is hidden size / query heads."""
    return cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]


# ---------------------------------------------------------------- yours

def dense_kv_bytes_per_token(cfg, bytes_per_number):
    """The module 5 formula, read from the configuration fields.

    Fields: num_hidden_layers, num_key_value_heads, head_dim_of(cfg). Return None when the configuration has no
    num_key_value_heads (no attention keys to store).
    """
    # TODO: bytes per token = 2 x layers x (kv heads x head dimension) x bytes per number; None if there is no kv-head field
    raise NotImplementedError("dense_kv_bytes_per_token: fill this in")


def expert_params(cfg):
    """Weights held by the experts of a mixture-of-experts model. Returns (resident, active), both counts of numbers.

    One expert is a gated feed-forward block with three weight matrices between hidden_size and moe_intermediate_size.
    Fields: num_hidden_layers, first_k_dense_replace (the first layers are dense and have no experts), n_routed_experts,
    n_shared_experts, num_experts_per_tok. Resident = every expert held in memory; active = the experts one token uses
    (the chosen routed ones plus the shared ones). Count the experts only; leave attention and embeddings out.
    """
    # TODO: numbers in one expert, then the layers that have experts, then resident and active experts
    raise NotImplementedError("expert_params: fill this in")


def latent_numbers_per_layer(cfg):
    """Numbers stored per token per layer when latent attention keeps the compressed form: one latent plus one positional key.

    Fields: kv_lora_rank (the latent length) and qk_rope_head_dim (the positional key length). There is no factor of two.
    """
    # TODO: add the two lengths
    raise NotImplementedError("latent_numbers_per_layer: fill this in")


def expanded_numbers_per_layer(cfg):
    """Numbers per token per layer if an implementation stored the expanded keys and values instead.

    Fields: num_attention_heads; per head a key of length qk_nope_head_dim + qk_rope_head_dim and a value of length v_head_dim.
    """
    # TODO: all keys of all heads, plus all values of all heads
    raise NotImplementedError("expanded_numbers_per_layer: fill this in")


def recurrent_state_bytes(cfg, bytes_per_number):
    """Bytes of state a recurrent model keeps for ONE sequence, however long it is.

    Each layer keeps a state of intermediate_size x state_size numbers and a short buffer of the last conv_kernel inputs
    over the same intermediate_size channels. Sum over num_hidden_layers.
    """
    # TODO: numbers in the state plus the buffer, per layer, then layers, then bytes
    raise NotImplementedError("recurrent_state_bytes: fill this in")


def windowed_kv_bytes(cfg, bytes_per_number, n_tokens):
    """Optional section. KV bytes for n_tokens if the implementation discards keys older than sliding_window."""
    # TODO: at most sliding_window positions are kept; each costs the dense per-token figure
    raise NotImplementedError("windowed_kv_bytes: fill this in")
