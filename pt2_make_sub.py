#!/usr/bin/env python3
"""Rank-blend submissions from data/l1x/<family>_ev.npy (aligned with our data/final_Rev.npy), issue #23 pt2.

  python pt2_make_sub.py OUT.csv 'core=0.5*v39+0.5*gbdt_w14' 'nets=luka_nn+luka_mnl+bce_w14' '0.65*core+0.35*nets'

Each argument NAME=EXPR defines a group as a weighted mean of normalised ranks (weights default to equal); the last
argument is the final expression. Groups are re-ranked before use, so a group's weight does not depend on its size.
"""
import re
import sys

import numpy as np
from scipy.stats import rankdata

D = "data"
E = np.load(f"{D}/eval.npz")
rowid = E["r_rowid"][np.load(f"{D}/final_Rev.npy")]
rk = lambda s: rankdata(s) / len(s)
env = {}


def ev(expr):
    terms = expr.split("+")
    ws, xs = [], []
    for t in terms:
        m = re.fullmatch(r"\s*(?:([\d.]+)\*)?(\w+)\s*", t)
        w, name = float(m.group(1) or 1), m.group(2)
        x = env[name] if name in env else rk(np.load(f"{D}/l1x/{name}_ev.npy"))
        ws.append(w); xs.append(x)
    return rk(sum(w * x for w, x in zip(ws, xs)) / sum(ws))


out = sys.argv[1]
for a in sys.argv[2:-1]:
    k, v = a.split("=", 1)
    env[k] = ev(v)
p = ev(sys.argv[-1])
assert len(p) == len(rowid) == len(np.unique(rowid)) == 529390 and np.isfinite(p).all()
with open(out, "w", encoding="utf-8", newline="") as f:
    f.write("rowid,predicted_probability\n")
    f.writelines(f"{r},{v:.6g}\n" for r, v in zip(rowid, p))
print(f"wrote {out}: {' | '.join(sys.argv[2:])}")
