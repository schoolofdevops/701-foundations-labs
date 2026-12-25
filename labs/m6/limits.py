"""What each configuration does NOT say, found by looking for the fields. SUPPLIED.

Run from the labs folder:  uv run python m6/limits.py
"""

from _common import all_configs, dtype_of

cfgs = all_configs()
print("field the dense formula needs          " + " ".join(f"{n:>11s}" for n in cfgs))
for field in ("num_key_value_heads", "head_dim", "num_attention_heads"):
    print(f"{field:38s} " + " ".join(f"{('yes' if field in c else 'no'):>11s}" for c in cfgs.values()))
print("\nthings no configuration states")
print("  numeric type of the cache the runtime allocates: the configuration lists only the type of the weights")
for n, c in cfgs.items():
    print(f"    {n:12s} weights type: {dtype_of(c)}" + (f", quantization: {c['quantization_config']['quant_method']} {c['quantization_config']['fmt']}" if "quantization_config" in c else ""))
print("  whether an implementation stores the compressed or the expanded form (latent attention)")
print("  whether an implementation discards keys older than the window (sliding window)")
print("  total parameter count: not a field in any of these files")
