"""Apply the dense KV formula (your function) to four configurations and say what comes out.

Run from the labs folder:  uv run python m6/dense_table.py
bytes per number is taken from the type the configuration lists for its weights; a runtime may store the cache in another type.
"""

from inferlab import variants
from _common import BYTES, all_configs, dtype_of

try:
    rows = []
    for name, cfg in all_configs().items():
        per_number = BYTES[dtype_of(cfg)]
        rows.append((name, cfg, per_number, variants.dense_kv_bytes_per_token(cfg, per_number)))
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")

print(f"{'configuration':13s} {'type':9s} {'layers':>6s} {'kv heads':>8s} {'head dim':>8s} {'formula bytes per token':>24s}")
for name, cfg, nb, got in rows:
    kv = cfg.get("num_key_value_heads", "-")
    hd = variants.head_dim_of(cfg) if "num_attention_heads" in cfg else "-"
    print(f"{name:13s} {dtype_of(cfg):9s} {cfg['num_hidden_layers']:6d} {str(kv):>8s} {str(hd):>8s} {('none: no kv heads' if got is None else format(got, ',')):>24s}")
