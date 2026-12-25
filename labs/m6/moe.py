"""Resident and active expert weights of the mixture-of-experts configuration, from your expert_params.

Run from the labs folder:  uv run python m6/moe.py
"""

from inferlab import configs, variants

cfg = configs.load_config("deepseek")
try:
    resident, active = variants.expert_params(cfg)
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")

print(f"layers with experts: {cfg['num_hidden_layers'] - cfg['first_k_dense_replace']} of {cfg['num_hidden_layers']}")
print(f"experts per layer: {cfg['n_routed_experts']} routed + {cfg['n_shared_experts']} shared; one token uses {cfg['num_experts_per_tok']} routed + {cfg['n_shared_experts']} shared")
print(f"expert weights resident: {resident:,} numbers ({resident / 1e9:,.1f} billion)")
print(f"expert weights active:   {active:,} numbers ({active / 1e9:,.1f} billion)")
print(f"active is {active / resident:.1%} of resident")
print("fields the KV formula reads: num_hidden_layers, num_key_value_heads, head dimension, bytes per number. None of them counts experts.")
