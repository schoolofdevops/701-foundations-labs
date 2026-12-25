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
    if "num_key_value_heads" not in cfg:
        return None
    return 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * head_dim_of(cfg) * bytes_per_number


def expert_params(cfg):
    per_expert = 3 * cfg["hidden_size"] * cfg["moe_intermediate_size"]
    moe_layers = cfg["num_hidden_layers"] - cfg["first_k_dense_replace"]
    resident = moe_layers * (cfg["n_routed_experts"] + cfg["n_shared_experts"]) * per_expert
    active = moe_layers * (cfg["num_experts_per_tok"] + cfg["n_shared_experts"]) * per_expert
    return resident, active


def latent_numbers_per_layer(cfg):
    return cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"]


def expanded_numbers_per_layer(cfg):
    heads = cfg["num_attention_heads"]
    return heads * (cfg["qk_nope_head_dim"] + cfg["qk_rope_head_dim"]) + heads * cfg["v_head_dim"]


def recurrent_state_bytes(cfg, bytes_per_number):
    per_layer = cfg["intermediate_size"] * (cfg["state_size"] + cfg["conv_kernel"])
    return cfg["num_hidden_layers"] * per_layer * bytes_per_number


def windowed_kv_bytes(cfg, bytes_per_number, n_tokens):
    return min(n_tokens, cfg["sliding_window"]) * dense_kv_bytes_per_token(cfg, bytes_per_number)
