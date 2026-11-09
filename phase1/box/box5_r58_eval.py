#!/usr/bin/env python3
"""box5 R58 evaluator: control vs candidate family val sides (any cache-row order) -> standalone AUC, box/pretest.py over a base
(default combo13's val side), and within-slate AUC on box3's cold slice (h_len = length of the event's own history, as box3_r3 /
magpie's audit: diff(h_off)[r_ev]) for h_len 0, 1-4, <= 4 and 5+ (clicked events only, pos-anchored as box3_j29.wauc).
  python box/box5_r58_eval.py CTL_VA CTL_RVA CAND_VA CAND_RVA [BASE]
"""
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

cv, cr, kv, kr = sys.argv[1:5]; base = sys.argv[5] if len(sys.argv) > 5 else "box/work/combo13/combo13_va.npy"
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
T = np.load("data/train.npz"); ev = T["r_ev"][vri]; hlen = np.diff(T["h_off"])[ev]


def to_pool(v, r):
    v = np.load(v).ravel(); r = np.load(r); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    assert not np.isnan(pos).any(), "file misses pool val rows"; return v[pos.astype(int)]


c, k = to_pool(cv, cr), to_pool(kv, kr)
Yv = y.reshape(-1, 10); H = hlen.reshape(-1, 10)[:, 0]; clk = Yv.sum(1) == 1


def wauc(s, m):
    S = s.reshape(-1, 10)[m]; Y = Yv[m]; ps = (S * Y).sum(1, keepdims=True)
    return float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9)


print(f"standalone AUC: control {roc_auc_score(y, c):.5f}  candidate {roc_auc_score(y, k):.5f}  d {roc_auc_score(y, k) - roc_auc_score(y, c):+.5f}")
for name, m in (("h_len 0", H == 0), ("h_len 1-4", (H >= 1) & (H <= 4)), ("h_len <= 4", H <= 4), ("h_len 5+", H >= 5)):
    m = m & clk
    print(f"within-slate {name:10s} ({m.sum():6,} clicked events): control {wauc(c, m):.4f}  candidate {wauc(k, m):.4f}  d {wauc(k, m) - wauc(c, m):+.4f}")
for nm, f, r in (("ctl", cv, cr), ("cand", kv, kr)):
    out = subprocess.run([sys.executable, "box/pretest.py", "--name", f"r58eval_{nm}", "--val", f, "--val-rows", r, "--base", base],
                         capture_output=True, text=True).stdout
    print(f"pretest {nm} over {base}: " + " | ".join(l for l in out.splitlines() if l.startswith(("PRETEST",)) or "alone" in l))
