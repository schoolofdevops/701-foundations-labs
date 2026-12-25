"""Print the guided list of fields for one configuration, with 'not in this file' for a missing one.

Run from the labs folder:  uv run python m6/fields.py deepseek     (or mamba, mistral)
"""

import sys

from inferlab import configs

GUIDE = [
    ("size", ["num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size"]),
    ("attention", ["num_attention_heads", "num_key_value_heads", "head_dim", "sliding_window"]),
    ("experts", ["n_routed_experts", "n_shared_experts", "num_experts_per_tok", "first_k_dense_replace", "moe_intermediate_size"]),
    ("latent attention", ["kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim"]),
    ("recurrent state", ["state_size", "conv_kernel"]),
    ("type", ["torch_dtype"]),
]

name = sys.argv[1] if len(sys.argv) > 1 else "mistral"
cfg = configs.load_config(name)
print(f"{configs.CONFIGS[name][0]}: model_type {cfg['model_type']}")
for group, keys in GUIDE:
    print(f"\n{group}")
    for k in keys:
        print(f"  {k:24s} {cfg[k] if k in cfg else 'not in this file'}")
