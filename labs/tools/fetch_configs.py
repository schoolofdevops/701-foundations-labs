"""Download the three model configuration files that module 6 reads. Run once, from the labs folder:

    uv run python tools/fetch_configs.py

Only config.json of each repository is downloaded: a few kilobytes, no model weights, no login.
"""

import os

from inferlab.configs import CONFIGS, fetch_all

paths = fetch_all()
for name, (repo, rev) in CONFIGS.items():
    print(f"[ok]   {name:9s} {repo} at {rev[:7]}: {os.path.getsize(paths[name])} bytes")
print("\nCONFIGS READY: three configuration files are in your cache.")
