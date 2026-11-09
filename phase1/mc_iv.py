#!/usr/bin/env python3
"""Gemini + ChatGPT convergent hypothesis: full-slate joint posterior-predictive scoring.

Average the ACTUAL 11-outcome multinomial probabilities over the joint posterior of (u, c_u), using the SAME draw
for all 10 candidates, applying the denominator BEFORE averaging. Our current pipeline marginalizes each candidate
independently with a point c_u -> misses the shared-u convexity and the c_u uncertainty that dominates for
low-activity users. Ablation: point baseline vs sample-u-only vs sample-(u + c_u).  Event-level paired bootstrap.
"""
import os
import sys
import numpy as np
from scipy.special import ive
from sklearn.metrics import roc_auc_score

sys.argv = sys.argv[:1]
exec(open("pskip_exp.py", encoding="utf-8").read().split('print("--- probability-weighted skips')[0])
# scope: X,P,c,d,beta, Vs,Qsum,Qp,icl, rows_u,it,rep,Yv,hasv,y, log_cd, M(unused here), kap? ; T=P? use T via X
S = int(os.environ.get("S", 64)); rng = np.random.default_rng(0)
b2, s2, g2, c0 = 4.71, 2.25, 0.322, 2.79
T = X.T if hasattr(X, "T") else __import__("numpy").load  # pskip_exp imported taste_exp as X; T is in pskip scope
Ai = ive(d / 2, np.maximum(s2 * icl, 1e-6)) / ive(d / 2 - 1, np.maximum(s2 * icl, 1e-6))
V2 = (Vs * Ai[:, None]).astype(np.float32)
Mn = (b2 * (Qsum - Qp)).astype(np.float64)                 # per-user natural param kappa*mu
kap = np.linalg.norm(Mn, axis=1); mu = Mn / np.maximum(kap[:, None], 1e-9)

# ---- per-user c_u posterior (Laplace): from historical events before c, outcome vs slate log-attraction a_e
import taste_exp as TE
Tt = TE.T; r_ts = Tt["e_ts"][Tt["r_ev"]]; mtr = r_ts < c
ru_, ri_, rv_, ry_ = Tt["r_user"][mtr], Tt["r_item"][mtr], Tt["r_ev"][mtr], Tt["r_click"][mtr]
hk = np.unique(np.repeat(np.arange(len(Tt["e_ts"])), np.diff(Tt["h_off"])).astype(np.int64) * P.NI + Tt["h_item"])
qk = rv_.astype(np.int64) * P.NI + ri_; ps = np.clip(np.searchsorted(hk, qk), 0, len(hk) - 1)
repl = (hk[ps] == qk).astype(np.float64)
a0 = np.einsum("ij,ij->i", Mn[ru_], V2[ri_]); nb0 = np.linalg.norm(V2[ri_], axis=1)
zc = log_cd(kap[ru_]) - log_cd(np.sqrt(np.maximum(kap[ru_] ** 2 + (b2 * nb0) ** 2 + 2 * b2 * a0, 1e-12))) + g2 * repl
a_e = np.log(np.bincount(rv_, weights=np.exp(np.minimum(zc, 50)), minlength=len(Tt["e_ts"])) + 1e-300)
evt = np.unique(rv_); eu = Tt["e_user"][evt]; a_ev = a_e[evt]
clk = np.bincount(rv_, weights=ry_, minlength=len(Tt["e_ts"]))[evt] > 0
cu_map = np.full(P.NU, c0)
for _ in range(10):                                        # Newton on 1-D posterior, prior N(2.8,0.6^2)
    pn = 1 / (1 + np.exp(a_ev - cu_map[eu]))               # P(no click | c_u) = sigma(c_u - a_e)
    gr = np.bincount(eu, weights=(~clk) - pn, minlength=P.NU) - (cu_map - c0) / 0.36
    hs = np.bincount(eu, weights=pn * (1 - pn), minlength=P.NU) + 1 / 0.36
    cu_map = cu_map + gr / hs
cu_sd = 1.0 / np.sqrt(np.bincount(eu, weights=(1 / (1 + np.exp(a_ev - cu_map[eu]))) *
                                  (1 - 1 / (1 + np.exp(a_ev - cu_map[eu]))), minlength=P.NU) + 1 / 0.36)
print(f"c_u posterior: median MAP {np.median(cu_map):.2f}  median SD {np.median(cu_sd):.3f}  "
      f"SD of few-click users {np.median(cu_sd[np.bincount(eu,minlength=P.NU)<=3]):.3f}", flush=True)

ev_u = rows_u.reshape(-1, 10)[:, 0]; Cv = it.reshape(-1, 10); REP = rep.reshape(-1, 10); Vc = V2[Cv]; ne = len(ev_u)


def sample_w(kappa, n):
    kappa = np.maximum(kappa, 1e-6)
    bb = (-2 * kappa + np.sqrt(4 * kappa * kappa + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bb) / (1 + bb); cc = kappa * x0 + (d - 1) * np.log(1 - x0 * x0)
    w = np.empty((n, len(kappa))); todo = np.ones((n, len(kappa)), bool)
    while todo.any():
        z = rng.beta((d - 1) / 2, (d - 1) / 2, (n, len(kappa))); uu = rng.random((n, len(kappa)))
        ww = (1 - (1 + bb) * z) / (1 - (1 - bb) * z)
        acc = kappa * ww + (d - 1) * np.log(1 - x0 * ww) - cc >= np.log(uu)
        take = acc & todo; w[take] = ww[take]; todo &= ~acc
    return w


def run(su, sc, M_=S):
    PA = np.zeros(ne); PW = np.zeros((ne, 10))
    for s0 in range(0, ne, 4000):
        sl = slice(s0, min(s0 + 4000, ne)); B = sl.stop - sl.start
        mu_b, ka, Vc_b, rep_b = mu[ev_u[sl]], kap[ev_u[sl]], Vc[sl], REP[sl]
        cm, cs = cu_map[ev_u[sl]], cu_sd[ev_u[sl]]
        reps = M_ if (su or sc) else 1
        if su:
            w = sample_w(ka, reps); g = rng.standard_normal((reps, B, d))
            g -= (g * mu_b[None]).sum(-1, keepdims=True) * mu_b[None]; g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9
            u = w[..., None] * mu_b[None] + np.sqrt(np.maximum(1 - w * w, 0))[..., None] * g
        else:
            u = np.broadcast_to(mu_b[None], (reps, B, d))
        cc = cm[None] + cs[None] * rng.standard_normal((reps, B)) if sc else np.broadcast_to(cm[None], (reps, B))
        z = b2 * np.einsum("sbd,bkd->sbk", u, Vc_b) + g2 * rep_b[None]
        m = np.maximum(z.max(2), cc)
        ez = np.exp(z - m[..., None]); den = ez.sum(2) + np.exp(cc - m)
        PA[sl] = (1 - np.exp(cc - m) / den).mean(0); PW[sl] = (ez / den[..., None]).mean(0)
    return PA, PW.ravel()


ne_ev = ne; Yev = Yv; rng2 = np.random.default_rng(1)
def paired(a, b):  # event-level bootstrap on global row AUC
    d_ = []
    A, Bm = a.reshape(ne, 10), b.reshape(ne, 10); Y = y.reshape(ne, 10)
    for _ in range(200):
        i = rng2.integers(0, ne, ne); d_.append(roc_auc_score(Y[i].ravel(), Bm[i].ravel()) - roc_auc_score(Y[i].ravel(), A[i].ravel()))
    return f"{np.mean(d_):+.5f} ({np.percentile(d_,2.5):+.5f}..{np.percentile(d_,97.5):+.5f})"


base_pa, base_pw = run(False, False)
# what the pipeline actually ships (postU): each candidate's exp-utility marginalised over the vMF posterior on its own,
# with the MAP c_u. "point" plugs in u = mu, so a gain over "point" is not a gain over the pipeline.
nbv = np.linalg.norm(Vc, axis=-1); acv = np.einsum("ed,ekd->ek", Mn[ev_u], Vc); kv = kap[ev_u][:, None]
Zm = log_cd(kv) - log_cd(np.sqrt(np.maximum(kv ** 2 + (b2 * nbv) ** 2 + 2 * b2 * acv, 1e-12))) + g2 * REP
cmv = cu_map[ev_u][:, None]; mm = np.maximum(Zm.max(1, keepdims=True), cmv)
ezm = np.exp(Zm - mm); denm = ezm.sum(1, keepdims=True) + np.exp(cmv - mm)
marg_pa, marg_pw = (1 - np.exp(cmv - mm) / denm)[:, 0], (ezm / denm).ravel()
print(f"\n{'variant':22s} {'has-click':>10s} {'global':>9s}")
print(f"{'point (u=mode,c=MAP)':22s} {roc_auc_score(hasv, base_pa):10.4f} {roc_auc_score(y, base_pw):9.5f}")
print(f"{'per-candidate marginal':22s} {roc_auc_score(hasv, marg_pa):10.4f} {roc_auc_score(y, marg_pw):9.5f}   "
      f"global paired vs point {paired(base_pw, marg_pw)}  (= pipeline postU)", flush=True)
for su, sc, nm in [(True, False, "sample u"), (False, True, "sample c_u"), (True, True, "sample u + c_u")]:
    pa, pw = run(su, sc)
    print(f"{nm:22s} {roc_auc_score(hasv, pa):10.4f} {roc_auc_score(y, pw):9.5f}   global paired vs point {paired(base_pw, pw)}"
          f"  vs per-candidate marginal {paired(marg_pw, pw)}", flush=True)
    if su and sc:
        np.save("data/mc_pany_day6.npy", pa); np.save("data/mc_pwithin_day6.npy", pw)
