#!/usr/bin/env python3
"""vincent: TWO-PERIOD screen. Each label-free within-slate column is gated on val (base B176, pool labels) AND on day 6
(base box5_d6_base, box5_d6_y), house-style splits in each period, select {0,1} / confirm {2,3}. Pass = positive on both
confirm halves in BOTH periods with the same sign of g. Columns from vin/feat_{va,d6}.npz (same builder, cut C4 / C6)."""
import os, sys, itertools; sys.path.insert(0, "box"); import numpy as np
from multiprocessing import Pool
import vincent_gate as G
from sklearn.metrics import roc_auc_score as AUC
from scipy.special import ndtri
from scipy.stats import rankdata
pr = lambda x: ndtri(rankdata(x) / (len(x) + 1))
P = {"va": dict(F=dict(np.load("vin/feat_va.npz")), y=G.y, b=pr(np.load("vin/dl/box3_B176_va.npy").astype(float).ravel())),
     "d6": dict(F=dict(np.load("vin/feat_d6.npz")), y=np.load("vin/dl/box5_d6_y.npy").astype(int), b=pr(np.load("vin/dl/box5_d6_base_va.npy").astype(float)))}
for k, d in P.items():
    E = len(d["y"]) // 10; r = np.random.default_rng(0); S = []
    for _ in range(2):
        h = np.repeat(r.random(E) < 0.5, 10); S += [h, ~h]
    d["S"] = S
GRID = G.GRID
def gate(d, c):
    y, b = d["y"], d["b"]; ds, gs = [], []
    for tr in d["S"]:
        te = ~tr; a = [AUC(y[tr], b[tr] + g * c[tr]) for g in GRID]; g = float(GRID[int(np.argmax(a))])
        ds.append(AUC(y[te], b[te] + g * c[te]) - AUC(y[te], b[te])); gs.append(g)
    return np.array(ds), gs
TS = ["t_svd24", "t_svd8", "t_ppmi16"]; US = ["uev", "uclk", "ukeys", "hlen", "unc", "udays", "urec"]; IS = ["pop", "shows", "ctr", "iage", "irec", "rep"]
pairs = [(t, z) for t in TS for z in US + IS] + [(i, u) for i in IS for u in US] + list(itertools.combinations(IS, 2))
def col(F, a, c):
    return G.within((F[a].astype(float) - F[a].mean()) * (F[c].astype(float) - F[c].mean()))
def run(p):
    out = {}
    for k, d in P.items():
        ds, gs = gate(d, col(d["F"], *p)); out[k] = (ds, gs)
    return p, out
if __name__ == "__main__":
    with Pool(4) as pool:
        for p, o in pool.imap(run, pairs):
            (dv, gv), (d6, g6) = o["va"], o["d6"]
            sv, s6 = np.sign(np.median(gv)), np.sign(np.median(g6))
            ok = (dv[2:] > 0).all() and (d6[2:] > 0).all() and dv[:2].mean() > 0 and d6[:2].mean() > 0 and sv == s6 and sv != 0
            print(f"{p[0]}x{p[1]}: VAL {dv.mean():+.6f} [{' '.join(f'{x*1e6:.0f}' for x in dv)}] g~{np.median(gv):+.3f} | D6 {d6.mean():+.6f} [{' '.join(f'{x*1e6:.0f}' for x in d6)}] g~{np.median(g6):+.3f}" + ("  BOTH" if ok else ""), flush=True)
