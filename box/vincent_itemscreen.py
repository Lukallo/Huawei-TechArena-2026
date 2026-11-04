#!/usr/bin/env python3
"""vincent: two-period screen of ITEM-ONLY within-slate forms (no user / taste input, so no user-side shift):
CTR log-odds with beta shrinkage m in {10, 50, 200}, CTR lower bound (beta 5th pct, m 50), impressions x CTR (= box1 i_limp x i_ctr),
within-slate ranks of CTR / impressions, CTR minus slate max CTR. Base val = probit-rank(FINALa10) - 0.02 slateatt (box3 seed-0 file),
base d6 = box5_d6_base; select {0,1} / confirm {2,3} per period; BOTH = both confirm halves > 0 in both periods, same g sign."""
import os, sys; sys.path.insert(0, "box"); import numpy as np
from multiprocessing import Pool
from scipy.stats import beta as B
from sklearn.metrics import roc_auc_score as AUC
import vincent_gate as G
T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz"); r_ts = T["e_ts"][T["r_ev"]]; ri = T["r_item"].astype(np.int64)
def cols(cut, items):
    pre = r_ts < cut; c = np.bincount(ri[pre & T["r_click"].astype(bool)], minlength=50000).astype(float); n = np.bincount(ri[pre], minlength=50000).astype(float)
    g0 = c.sum() / n.sum(); out = {}
    for m in (10, 50, 200):
        p = (c + m * g0) / (n + m); out[f"lo{m}"] = np.log(p / (1 - p))[items]
    out["lcb50"] = B.ppf(0.05, c + 50 * g0, n - c + 50 * (1 - g0))[items]
    p = out["lo50"]; li = np.log1p(n[items])
    out["imp_x_ctr"] = (li - li.mean()) * (p - p.mean())
    R = lambda x: x.reshape(-1, 10).argsort(1).argsort(1).ravel().astype(float)
    out["rk_ctr"] = R(p); out["rk_imp"] = R(li); out["ctr_minus_max"] = (p.reshape(-1, 10) - p.reshape(-1, 10).max(1, keepdims=True)).ravel()
    return {k: G.within(v) for k, v in out.items()}
pr = G.pr
P = {"va": dict(y=G.y, b=pr(np.load("vin/dl/box3_FINALa10_va.npy").astype(float).ravel()) + 0.02 * np.load("vin/out/vincent_slateatt_va.npy").astype(float),
                C=cols(1737676800, T["r_item"][Z["va_rowidx"]].astype(np.int64))),
     "d6": dict(y=np.load("vin/dl/box5_d6_y.npy").astype(int), b=pr(np.load("vin/dl/box5_d6_base_va.npy").astype(float)),
                C=cols(1737849600, T["r_item"][np.load("vin/dl/magpie_d6_rows.npy")].astype(np.int64)))}
for d in P.values():
    E = len(d["y"]) // 10; r = np.random.default_rng(0); d["S"] = []
    for _ in range(2):
        h = np.repeat(r.random(E) < 0.5, 10); d["S"] += [h, ~h]
def gate(d, c):
    ds, gs = [], []
    for tr in d["S"]:
        te = ~tr; a = [AUC(d["y"][tr], d["b"][tr] + g * c[tr]) for g in G.GRID]; g = float(G.GRID[int(np.argmax(a))])
        ds.append(AUC(d["y"][te], d["b"][te] + g * c[te]) - AUC(d["y"][te], d["b"][te])); gs.append(g)
    return np.array(ds), gs
def run(k):
    return k, {p: gate(d, d["C"][k]) for p, d in P.items()}
if __name__ == "__main__":
    with Pool(4) as pool:
        for k, o in pool.imap(run, list(P["va"]["C"])):
            (dv, gv), (d6, g6) = o["va"], o["d6"]
            ok = (dv[2:] > 0).all() and (d6[2:] > 0).all() and dv[:2].mean() > 0 and d6[:2].mean() > 0 and np.sign(np.median(gv)) == np.sign(np.median(g6)) != 0
            print(f"{k}: VAL {dv.mean():+.6f} [{' '.join(f'{x*1e6:.0f}' for x in dv)}] g~{np.median(gv):+.3f} | D6 {d6.mean():+.6f} [{' '.join(f'{x*1e6:.0f}' for x in d6)}] g~{np.median(g6):+.3f}" + ("  BOTH" if ok else ""), flush=True)
