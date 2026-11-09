#!/usr/bin/env python3
"""osprey R70: twin-supervised denoised head. The light recipe of magpie's mg_r45_score.py (POINT taste block from a sphfit + estimated
exposure block + c_u + repeat -> structural 11-way MNL stage 1, cross-fitted -> shallow LightGBM residual head), built identically on
twin v5 seeds and on REAL day-4 val (first event per user in [C4, C4 + 1 d), inputs < C4). The stage-2 head is trained
  (a) on real 0/1 clicks, cross-fitted on 4 event folds (control = mg_r45_score POINT),
  (b) on the TWINS with the TRUE click probability p* (generator softmax, twin.npz 'p') as a soft label (cross_entropy objective),
      pooled over the twin seeds, applied to the real block (real stage-1 logit as init score),
  (c) (a) with (b)'s logit as one extra feature (cross-fitted).
Point vectors = R10 w1.5 sphfit at C4 on BOTH sides (the twins have no R25). Run from the r6 worktree root (mg_c4_twin3_common).
  TWINS=<dir1,dir2,...> REAL=<data dir> VREAL=<real sphfit> python <repo>/box/osprey_r70.py
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "tools/loop")
from mg_c4_twin3_common import C4, DAY, NU, NI, K, F32, unit, basis, user_sum, group_means, first_events, rep_flags  # noqa: E402

t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
NT = int(os.environ.get("NT", 16)); SV = "sphfit_c1737676800_k24_lw_r10umix_nc_w1.5.npy"


def block(D_, VP, twin=False):
    T = np.load(f"{D_}/train.npz")
    o = np.argsort(T["r_ev"], kind="stable"); C = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10).astype(bool)
    eu = T["e_user"].astype(np.int64); ets = T["e_ts"]; hoff = T["h_off"]; hitem = T["h_item"].astype(np.int64); hts = T["h_ts"]
    REP, _ = rep_flags(C, hoff, hitem); VE = first_events(eu, ets, C4, C4 + DAY); nv = len(VE)
    pre = np.flatnonzero(ets < C4); hu = np.repeat(eu, np.diff(hoff)); okh = hts < C4
    key = np.unique(np.r_[hu[okh] * NI + hitem[okh], np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]]); Lu, Li = key // NI, key % NI
    sk = ~Y[pre]; Su = np.repeat(eu[pre], 10)[sk.ravel()]; Si = C[pre][sk]; Iu = np.repeat(eu[pre], 10); Ii = C[pre].ravel()
    n_ev = np.bincount(eu[pre], minlength=NU).astype(float); n_hc = np.bincount(eu[pre], weights=Y[pre].any(1), minlength=NU)
    n_clk = np.bincount(Lu, minlength=NU).astype(float)
    vu = np.repeat(eu[VE], 10); vi = C[VE].ravel(); vy = Y[VE].ravel().astype(np.int8); vrep = REP[VE].ravel().astype(F32)
    vL = np.repeat(np.diff(hoff)[VE], 10).astype(F32)
    V = unit(np.load(VP).astype(np.float64)).astype(F32); Q = user_sum(Lu, Li, V); r = np.linalg.norm(Q, axis=1) / np.maximum(n_clk, 1)
    Uu = unit(Q).astype(F32); Qs = unit(user_sum(Su, Si, V)).astype(F32); s = np.einsum("nd,nd->n", Uu[vu], V[vi]); w = (n_clk / (n_clk + 5))[vu]
    taste = {"pt_s": s, "pt_sw": (s * w).astype(F32), "pt_skip": np.einsum("nd,nd->n", Qs[vu], V[vi]), "pt_r": r[vu].astype(F32)}
    G, lab, ni = basis(Iu, Ii); lab0 = np.maximum(lab, 0)
    nug = np.bincount(Iu * K + lab0[Ii], minlength=NU * K).reshape(NU, K).astype(float); pg = nug.sum(0) / nug.sum(); a0 = 32.0
    LP = np.log(((a0 * pg + nug) / (a0 + nug.sum(1, keepdims=True))) / pg).astype(F32)
    m = group_means(G, lab, ni.astype(float)); Eh = unit(user_sum(Iu, Ii, G)).astype(F32); g = lab0[vi]
    expo = dict(x_lpi=LP[vu, g], x_win=np.einsum("nd,nd->n", Eh[vu], G[vi] - m[g]), x_ef=np.einsum("nd,nd->n", Eh[vu], G[vi]))
    rate = (n_hc + 5 * n_hc.sum() / n_ev.sum()) / (n_ev + 5)
    c_hat = np.log(rate / (1 - rate))[vu].astype(F32); c_n = np.log1p(n_ev)[vu].astype(F32)
    slot = {**taste, **expo, "rep": vrep}; ks = list(slot)
    Xs = np.stack([slot[k] for k in ks], 1).reshape(nv, 10, -1).astype(np.float64); Xo = np.stack([c_hat[::10], c_n[::10]], 1).astype(np.float64)
    fold = np.arange(nv) * 2654435761 % 2 ** 32 % 4; P1 = np.zeros((nv, 10)); Yv = Y[VE]
    for f in range(4):
        b_, c_ = mnl_fit(Xs, Xo, fold != f, Yv); P1[fold == f] = mnl_pred(Xs[fold == f], Xo[fold == f], b_, c_)
    p1 = np.clip(P1.ravel(), 1e-6, 1 - 1e-6); z1 = np.log(p1 / (1 - p1)).astype(F32)
    feats = np.column_stack([slot[k] for k in ks] + [c_hat, c_n, vL, np.log1p(n_clk)[vu], z1]).astype(F32)
    out = dict(feats=feats, z1=z1, y=vy, fold=np.repeat(fold, 10), Yv=Yv, nv=nv)
    if twin:
        out["pstar"] = np.load(f"{D_}/twin.npz")["p"][VE].ravel().astype(np.float64)
    log(f"block {D_}: {nv:,} events, MNL global {roc_auc_score(vy, p1):.5f}")
    return out


def mnl_fit(Xs, Xo, tr, Yv):
    p, q = Xs.shape[2], Xo.shape[1] + 1; Xo1 = np.c_[np.ones(len(Xo)), Xo]; yy = Yv[tr]; Xs_, Xo_ = Xs[tr], Xo1[tr]

    def f(th):
        b, c = th[:p], th[p:]; z = Xs_ @ b; zo = Xo_ @ c; mx = np.maximum(z.max(1), zo)
        ez = np.exp(z - mx[:, None]); eo = np.exp(zo - mx); den = ez.sum(1) + eo; pr = ez / den[:, None]; po = eo / den
        ll = (z * yy).sum() + (zo * ~yy.any(1)).sum() - (mx + np.log(den)).sum()
        return -ll / len(tr), -np.r_[np.einsum("nk,nkp->p", yy - pr, Xs_), Xo_.T @ ((~yy.any(1)) - po)] / len(tr)
    th = minimize(f, np.zeros(p + q), jac=True, method="L-BFGS-B").x; return th[:p], th[p:]


def mnl_pred(Xs, Xo, b, c):
    z = Xs @ b; zo = np.c_[np.ones(len(Xo)), Xo] @ c; mx = np.maximum(z.max(1), zo); ez = np.exp(z - mx[:, None])
    return ez / (ez.sum(1) + np.exp(zo - mx))[:, None]


def wauc(sc, Yv):
    S = sc.reshape(-1, 10); ok = Yv.sum(1) == 1; s, yv = S[ok], Yv[ok]; sp_ = s[yv][:, None]; neg = ~yv
    return float(((((s < sp_) & neg).sum(1) + 0.5 * ((s == sp_) & neg).sum(1)) / neg.sum(1)).mean())


PRM = dict(learning_rate=0.03, num_leaves=7, min_data_in_leaf=500, lambda_l2=10, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
           verbose=-1, num_threads=NT)
R = block(os.environ.get("REAL", "data"), os.environ["VREAL"])
TW = [block(d, f"{d}/{SV}", twin=True) for d in os.environ["TWINS"].split(",")]
sig = lambda z: 1 / (1 + np.exp(-z))
# (a) real 0/1 head, cross-fitted
pa = np.zeros(len(R["y"])); za = np.zeros(len(R["y"]))
for sd in range(2):
    for f in range(4):
        tr, te = R["fold"] != f, R["fold"] == f
        m = lgb.train(dict(PRM, objective="binary", seed=sd), lgb.Dataset(R["feats"][tr], R["y"][tr], init_score=R["z1"][tr]), 300)
        za[te] += (R["z1"][te] + m.predict(R["feats"][te], raw_score=True)) / 2
pa = sig(za)
# (b) twin p* head, pooled twins -> real
Ft = np.concatenate([t["feats"] for t in TW]); Pt = np.concatenate([t["pstar"] for t in TW]); Zt = np.concatenate([t["z1"] for t in TW])
zb = np.zeros(len(R["y"]))
for sd in range(2):
    m = lgb.train(dict(PRM, objective="cross_entropy", seed=sd), lgb.Dataset(Ft, Pt, init_score=Zt), 300)
    zb += (R["z1"] + m.predict(R["feats"], raw_score=True)) / 2
    if sd == 0:
        t0_ = TW[0]; zt = t0_["z1"] + m.predict(t0_["feats"], raw_score=True)
        log(f"twin-p* head on its own twin seed 1: AUC vs y {roc_auc_score(t0_['y'], zt):.5f} (stage-1 {roc_auc_score(t0_['y'], t0_['z1']):.5f}, oracle p* {roc_auc_score(t0_['y'], t0_['pstar']):.5f})")
pb = sig(zb)
# (c) real head with (b)'s logit as an extra feature
Fc = np.column_stack([R["feats"], zb.astype(F32)]); zc = np.zeros(len(R["y"]))
for sd in range(2):
    for f in range(4):
        tr, te = R["fold"] != f, R["fold"] == f
        m = lgb.train(dict(PRM, objective="binary", seed=sd), lgb.Dataset(Fc[tr], R["y"][tr], init_score=R["z1"][tr]), 300)
        zc[te] += (R["z1"][te] + m.predict(Fc[te], raw_score=True)) / 2
pc = sig(zc)
y = R["y"]; f4 = R["fold"]
fa = lambda p: np.array([roc_auc_score(y[f4 == f], p[f4 == f]) for f in range(4)])
A = fa(pa)
print(f"\nREAL day-4 val ({R['nv']:,} events): stage-1 MNL {roc_auc_score(y, sig(R['z1'])):.5f}")
for nm, p in (("(a) real 0/1 head", pa), ("(b) twin-p* head", pb), ("(c) real head + (b) logit", pc)):
    F_ = fa(p); print(f"  {nm:28s} global {roc_auc_score(y, p):.5f} within {wauc(p, R['Yv']):.5f}  d vs (a) {roc_auc_score(y, p) - roc_auc_score(y, pa):+.5f} folds {np.round((F_ - A) * 1e5).astype(int)}e-5")
print("R70_DONE")
