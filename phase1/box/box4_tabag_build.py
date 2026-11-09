#!/usr/bin/env python3
"""box4 TA-BAG (lane proposal 0ed7ff1d), BUILD ONLY (no read): box3_g5_extra.py run verbatim with ONE substitution, COLS = g6_cols with
EXK=() (taste block only) and seed=SEED (the MiniBatchKMeans partition seed; the ALS fit itself stays at its pinned seed 0).
  SEED=s MODE=val|final CACHE=box/work/k24 OUT=box/work/tabag/ta_{mode}_s{s}.npz python box/box4_tabag_build.py
Output = box3_g5_extra's npz (Ftr / Ate / names / Rtr / Rte) with the 15 ta columns for that partition seed."""
import os
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); p = f"{H}/box/box3_g5_extra.py"; src = open(p).read()
old = 'COLS = g6_cols if os.environ.get("G6") == "1" else g5_cols'
assert src.count(old) == 1
src = src.replace(old, 'import functools; COLS = functools.partial(g6_cols, EXK=(), seed=int(os.environ["SEED"]))   # box4 TA-BAG')
exec(compile(src, p, "exec"), {"__name__": "__main__", "__file__": p})
