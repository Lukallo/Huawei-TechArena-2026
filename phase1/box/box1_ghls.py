#!/usr/bin/env python3
"""List release assets (box/ghrel.py has only upload / download): python box/box1_ghls.py box-results-3 box-candidates ...
Prints 'release name size' per asset; reuses ghrel.py's token / release / assets helpers (run from the repo root)."""
import sys
src = open("box/ghrel.py").read().split("cmd, tag = sys.argv")[0]; exec(src)
for t in sys.argv[1:]:
    try:
        for a in assets(release(t)): print(t, a["name"], a["size"])
    except Exception as e: print(t, "ERR", e)
