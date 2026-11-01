#!/usr/bin/env python3
"""Q45 step 0 scoring: standalone AUC, global and within-event Spearman vs tsfx24g and the r6_a1 team blend.
Within-event Spearman = Pearson of the within-event centred ranks (rank within the 10-row slate, minus 5.5), pooled.
  python r6b_q45_score.py data/pt2tsx24e_q45seq_va_seed0.npy [...]
"""
import glob
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = "data"
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{D}/luka_v94/data/s4_Rva.npy"); keep = np.isin(mR, sR)
y = np.load(f"{D}/ovn_yva.npy")
g = np.load(f"{D}/pt2tsx24g_pva_bag.npy"); a1 = np.load(f"{D}/r6_a1_va.npy")
assert (np.load(f"{D}/pt2tsx24g_Rva.npy") == mR).all() and len(a1) == keep.sum()


def win(p):
    return np.argsort(np.argsort(p.reshape(-1, 10), 1), 1).ravel() - 4.5


def stats(p, ref, m=None):
    yy = y if m is None else y[m]
    pp = p if m is None else p[m]
    return (np.corrcoef(rankdata(pp), rankdata(ref))[0, 1], np.corrcoef(win(pp), win(ref))[0, 1])


refs = {"mnlx_w14": np.mean([np.load(f) for f in sorted(glob.glob(f"{D}/pt2wb_mnlx_warm_k14_va_seed*.npy"))], 0)}
for f in sys.argv[1:] or []:
    refs[f] = np.load(f)
print(f"tsfx24g AUC {roc_auc_score(y, g):.5f} | r6_a1 AUC (kept) {roc_auc_score(y[keep], a1):.5f}")
for n, p in refs.items():
    gs, ws = stats(p, g); gs1, ws1 = stats(p[keep], a1)
    print(f"{n}: AUC {roc_auc_score(y, p):.5f}  vs tsfx24g global {gs:.4f} within {ws:.4f} | vs r6_a1 global {gs1:.4f} within {ws1:.4f}")
