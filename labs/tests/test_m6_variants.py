"""Checks the five functions you write in inferlab/variants.py against the caches and weights a real library builds from tiny
random models (nothing is downloaded). Counts are exact integers. A failure names the check, never the expected numbers."""

import pytest
import torch
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM, MambaConfig, MambaForCausalLM, MistralConfig, MistralForCausalLM

from inferlab import variants

TOKENS = torch.arange(9)[None]


def _fail(msg):
    pytest.fail(msg, pytrace=False)


def _tiny_deepseek():
    c = DeepseekV3Config(
        vocab_size=100, hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=3,
        first_k_dense_replace=1, num_attention_heads=4, num_key_value_heads=4, n_routed_experts=8, num_experts_per_tok=2,
        n_shared_experts=1, n_group=2, topk_group=1, kv_lora_rank=12, q_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=10,
    )
    return c, DeepseekV3ForCausalLM(c).eval()


def test_dense_kv_bytes_per_token_matches_a_real_cache():
    for kv_heads in (4, 2, 1):
        c = MistralConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=kv_heads)
        with torch.inference_mode():
            cache = MistralForCausalLM(c).eval()(TOKENS, use_cache=True).past_key_values
        stored = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size() for l in cache.layers)
        got = variants.dense_kv_bytes_per_token(c.to_dict(), 4)
        if got is None or got * TOKENS.shape[1] != stored:
            _fail(f"dense: with {kv_heads} kv heads your per-token figure times the tokens does not equal the bytes the cache stores")


def test_dense_formula_has_no_answer_without_kv_heads():
    cfg = MambaConfig(vocab_size=100, hidden_size=16, num_hidden_layers=2).to_dict()
    if variants.dense_kv_bytes_per_token(cfg, 4) is not None:
        _fail("dense: a configuration with no num_key_value_heads has no keys to store; return None")


def test_expert_params_match_the_weights_of_a_real_model():
    c, model = _tiny_deepseek()
    routed = sum(p.numel() for n, p in model.named_parameters() if ".experts." in n)
    shared = sum(p.numel() for n, p in model.named_parameters() if "shared_experts" in n)
    resident, active = variants.expert_params(c.to_dict())
    if resident != routed + shared:
        _fail("experts: resident does not equal the expert weights the model holds")
    if active != routed * c.num_experts_per_tok // c.n_routed_experts + shared:
        _fail("experts: active does not equal the chosen routed experts plus the shared ones")


def test_latent_attention_stores_the_compressed_form_and_expanded_is_bigger():
    c, model = _tiny_deepseek()
    with torch.inference_mode():
        cache = model(TOKENS, use_cache=True).past_key_values
    layer = cache.layers[0]
    stored_per_layer = layer.keys.shape[-1] + layer.values.shape[-1]
    if layer.keys.shape[1] != 1 or variants.latent_numbers_per_layer(c.to_dict()) != stored_per_layer:
        _fail("latent: the numbers per token per layer do not equal what the library cache stores")
    attn = model.model.layers[0].self_attn
    expanded = attn.kv_b_proj.out_features + c.num_attention_heads * c.qk_rope_head_dim
    if variants.expanded_numbers_per_layer(c.to_dict()) != expanded:
        _fail("expanded: the numbers per token per layer do not equal the keys and values the layer builds from the latent")


def test_recurrent_state_is_fixed_and_matches_a_real_cache():
    c = MambaConfig(vocab_size=100, hidden_size=16, num_hidden_layers=2, state_size=16, expand=2, conv_kernel=4, time_step_rank=4)
    model = MambaForCausalLM(c).eval()
    sizes = []
    with torch.inference_mode():
        for n in (5, 30):
            cache = model(torch.arange(n)[None], use_cache=True).cache_params
            held = []
            for l in cache.layers:
                for store in (l.conv_states, l.recurrent_states):
                    held += list(store.values()) if isinstance(store, dict) else [store]
            sizes.append(sum(t.numel() * t.element_size() for t in held))
    if sizes[0] != sizes[1]:
        _fail("state: the real cache changed size with the sequence length (the test setup is wrong)")
    if variants.recurrent_state_bytes(c.to_dict(), 4) != sizes[0]:
        _fail("state: your bytes for one sequence do not equal what the real cache holds")
