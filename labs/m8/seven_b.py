"""Optional: the worksheet for a 7B-class model on a 24 GiB card, from its configuration file. An ESTIMATE, nothing is measured.

Run from the labs folder:  uv run python m8/seven_b.py
Needs the Mistral configuration of module 6 in your cache (python tools/fetch_configs.py fetches it). No weights are loaded.
"""

import _common
from _common import GIB, mib

c = _common.need_capacity()
from inferlab import configs

cfg = configs.load_config("mistral")
BPN, TOKENS, CARD, HEADROOM, OVERHEAD = 2, 4096, 24 * GIB, 0.10, 1 * GIB
try:
    print(f"ESTIMATE from a configuration file: {c.parameter_count(cfg):,} parameters, bfloat16, card of 24 GiB, headroom {HEADROOM:.0%}, overhead assumed {OVERHEAD // GIB} GiB")
    print(f"{'sequences':>9s} {'weights':>9s} {'KV cache':>9s} {'workspace':>10s} {'overhead':>9s} {'total':>9s}  fits    (GiB; logits of all {TOKENS:,} positions)")
    for n in (8, 16):
        p = c.estimate(cfg, BPN, TOKENS, n, OVERHEAD, positions_kept=TOKENS)
        row = [p[k] / GIB for k in ("weights", "kv_cache", "workspace", "overhead", "total")]
        print(f"{n:9d} {row[0]:9.2f} {row[1]:9.2f} {row[2]:10.2f} {row[3]:9.2f} {row[4]:9.2f}  {'yes' if c.fits(p['total'], CARD, HEADROOM) else 'no'}")
    for tokens in (4096, 8192):
        n = c.max_sequences(cfg, BPN, tokens, CARD, HEADROOM, OVERHEAD, positions_kept=tokens)
        print(f"most sequences of {tokens:,} tokens that fit: {n}")
except NotImplementedError as e:
    raise SystemExit(f"not written yet: {e}")
print("not measured: the context window assumes every token is stored; a runtime that drops old keys needs less")
