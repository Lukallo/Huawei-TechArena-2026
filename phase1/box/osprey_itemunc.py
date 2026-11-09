#!/usr/bin/env python3
"""osprey (box6) R17: item-uncertainty scoring. The pipeline's posterior predictive (pipeline.py USE_POST / POST_ITEM, ~l.356) already
integrates the USER over a vMF posterior and shrinks each ITEM's expected vector by the vMF mean resultant length A8(2 * clicks_i):
  E[exp(b u.v)] = c8(k_u) / c8(|M_u + b A_i v_i|),  M_u = b (sum_clicks v/3 - 0.1 sum_skips v/3),  k_u = |M_u|
This reproduces that score on the pool val rows and swaps ONLY the item-precision term:
  none            A_i = 1
  clicks (prod)   A_i = A8(2 * n_clk_i)
  fisher(l)       A_i = A8(2 * (n_clk_i + l * n_skip_i))   (shown-but-skipped impressions also inform v_i; l = 0.05 / 0.1 / 0.2 / 0.5)
  ctr-shrunk      A_i = A8(2 * n_imp_i * p_i)               (expected clicks at the item's CTR, a smoothed click count)
for both the production K24 sphere-8 vectors and R10 w1.5. Metric: within-slate AUC (clicked events) and pooled AUC of the 11-way
choice probability (with the pipeline's c0), on all rows and on rare items (<= 5 pre-C4 clicks). All pre-C4 data, leak-safe.
"""
import numpy as np
import pandas as pd
from scipy.special import ive
from sklearn.metrics import roc_auc_score

C4, NU, NI, D = 1737676800, 54456, 50000, 8
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; u = r_user[vri].astype(np.int64); it = r_item[vri].astype(np.int64)
pre = (e_ts < C4)[r_ev]
hu = np.r_[np.repeat(e_user, np.diff(h_off)), np.repeat(E["e_user"], np.diff(E["h_off"]))]
hi = np.r_[h_item, E["h_item"]]; ht = np.r_[h_ts, E["h_ts"]]; hk = ht < C4; ck = pre & (r_click == 1)
cl = pd.DataFrame({"u": np.r_[hu[hk], r_user[ck]], "i": np.r_[hi[hk], r_item[ck]], "t": np.r_[ht[hk], e_ts[r_ev[ck]]]}).drop_duplicates()
lu_, li_ = cl.u.values.astype(np.int64), cl.i.values.astype(np.int64)
sk = pre & (r_click == 0); su_, si_ = r_user[sk].astype(np.int64), r_item[sk].astype(np.int64)
assert ht[hk].max() < C4 and e_ts[r_ev[sk]].max() < C4
n_clk = np.bincount(li_, minlength=NI).astype(np.float64); n_skip = np.bincount(si_, minlength=NI).astype(np.float64)
n_imp = np.bincount(r_item[pre].astype(np.int64), minlength=NI).astype(np.float64)
p0 = (n_clk.sum()) / n_imp.sum(); ctr = (np.bincount(r_item[ck].astype(np.int64), minlength=NI) + 20 * 0.06) / (n_imp + 20)


def log_cd(k):
    k = np.maximum(k, 1e-6); return (D / 2 - 1) * np.log(k) - (np.log(ive(D / 2 - 1, k)) + k)


A8 = lambda k: ive(D / 2, np.maximum(k, 1e-6)) / ive(D / 2 - 1, np.maximum(k, 1e-6))
Y = y.reshape(-1, 10); clicked = Y.sum(1) == 1; rare = (n_clk[it] <= 5).reshape(-1, 10)


def wauc(s_, rows=None):
    S_ = np.asarray(s_).reshape(-1, 10); h = clicked.copy()
    if rows is not None:
        h &= (rows & (Y == 1)).any(1)                         # events whose CLICKED item is in the subset
    S_, Yv = S_[h], Y[h]; ps = (S_ * Yv).sum(1, keepdims=True)
    return float(((S_ < ps).sum(1) + 0.5 * ((S_ == ps).sum(1) - 1)).mean() / 9)


for vname, vf in (("production", "box/work/k24/sphfit_c1737676800_k24_lw.npy"), ("R10 w1.5", "box/work/k24/sphfit_c1737676800_k24_lw_r10umix_nc_w1.5.npy")):
    V = np.load(vf).astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True); Vu = V / 3.0
    Qs = np.zeros((NU, D)); np.add.at(Qs, lu_, Vu[li_]); Qk = np.zeros((NU, D)); np.add.at(Qk, su_, Vu[si_])
    print(f"== item vectors: {vname}", flush=True)
    arms = {"none": np.ones(NI), "clicks (prod)": A8(2 * n_clk)}
    for l in (0.05, 0.1, 0.2, 0.5):
        arms[f"fisher l={l:g}"] = A8(2 * (n_clk + l * n_skip))
    arms["ctr-shrunk"] = A8(2 * n_imp * ctr)
    for bt in (6.7,):
        Mk = bt * (Qs - 0.1 * Qk); kap = np.linalg.norm(Mk, axis=1)
        for name, Ai in arms.items():
            Vi = Vu * Ai[:, None]; a_ = np.einsum("ij,ij->i", Mk[u], Vi[it]); nb = np.linalg.norm(Vi[it], axis=1)
            k2 = np.sqrt(np.maximum(kap[u] ** 2 + (bt * nb) ** 2 + 2 * bt * a_, 1e-12))
            pp = log_cd(kap[u]) - log_cd(k2); Zp = pp.reshape(-1, 10); mx = np.maximum(Zp.max(1, keepdims=True), 3.9)
            pc = (np.exp(Zp - mx) / (np.exp(Zp - mx).sum(1, keepdims=True) + np.exp(3.9 - mx))).ravel()
            print(f"   b {bt:<4g} {name:16s} within all {wauc(pp):.4f}  rare-clicked {wauc(pp, rare):.4f}  pooled AUC(pclick) {roc_auc_score(y, pc):.5f}", flush=True)
print("OSPREY_ITEMUNC_DONE")
