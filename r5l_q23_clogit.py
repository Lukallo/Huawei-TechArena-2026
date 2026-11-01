#!/usr/bin/env python3
"""Q23 + Q16 gate 2: conditional logit S = a*logit(bag) + theta.x, x centred within event, cross-fitted 2-fold by user,
on ALL clicked val events (VAL_DAY=4, 1-9 clicks). Control = a-only fit. Reports
  * dWithin: cross-fitted within-event AUC change vs the control, paired user bootstrap (200);
  * dGlobal: share-only post-hoc global AUC change, z0 + (theta/a).x_centred on every row (has-click level unchanged),
    with theta/a from the other user fold, paired user bootstrap.
"""
import numpy as np
from sklearn.metrics import roc_auc_score as AUC

T = np.load("data/train.npz")
R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
u = T["r_user"][R].astype(np.int64)
bag = np.load("data/pt2tsx24e_pva_bag.npy")
z0 = np.log(np.clip(bag, 1e-6, 1 - 1e-6) / (1 - np.clip(bag, 1e-6, 1 - 1e-6)))
G = dict(np.load("data/r5l_q23_va.npz")); B = dict(np.load("data/r5l_q23_bil_va.npz"))
B.update({k.replace("bilA", "bilG"): v for k, v in np.load("data/r5l_q23_bil_va_glob.npz").items()})
zo = np.load("data/r5b_bilin_val_t24.npz"); pos = np.empty(R.max() + 1, np.int64); pos[zo["rows"].ravel()] = np.arange(zo["rows"].size)
B["bilold"] = zo["bil"].ravel()[pos[R]]
Q11 = dict(np.load("data/r5l_q23_q11_va.npz"))
Yall = y.reshape(-1, 10); Zall = z0.reshape(-1, 10); Uall = u[::10]
ok = (Yall.sum(1) >= 1) & (Yall.sum(1) <= 9)
Y, Z, U = Yall[ok], Zall[ok], Uall[ok]
fold = (U * 2654435761 % 1000003) % 2; fold_all = (Uall * 2654435761 % 1000003) % 2
uu, inv = np.unique(U, return_inverse=True); rng = np.random.default_rng(0)
W = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(200)]
uA, invA = np.unique(u, return_inverse=True); rng = np.random.default_rng(1)
WA = [np.bincount(rng.integers(0, len(uA), len(uA)), minlength=len(uA))[invA] for _ in range(100)]


def ev_auc(Y, S):
    sp_ = (S * Y).sum(1) / Y.sum(1); neg = Y == 0
    return (((S < sp_[:, None]) & neg).sum(1) + 0.5 * ((S == sp_[:, None]) & neg).sum(1)) / neg.sum(1)


def fit(Zt, Xt, Yt):
    """Newton on the multinomial (clicked items as successes) log-lik; params [a, theta...]."""
    D = np.concatenate([Zt[..., None], Xt], -1); th = np.zeros(D.shape[-1]); th[0] = 1.0; n = Yt.sum(1)
    for _ in range(30):
        L = D @ th; L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
        Ed = (P[..., None] * D).sum(1)
        g = ((Yt[..., None] * D).sum(1) - n[:, None] * Ed).sum(0)
        H = (n[:, None, None] * (np.einsum("bk,bki,bkj->bij", P, D, D) - Ed[:, :, None] * Ed[:, None, :])).sum(0)
        st = np.linalg.solve(H + 1e-6 * np.eye(len(th)), g); th += st
        if np.abs(st).max() < 1e-7:
            break
    return th


def prep(v):
    x = v.reshape(-1, 10).astype(np.float64); x = x - x.mean(1, keepdims=True); return x / (x[ok].std() + 1e-12)


S0 = np.empty_like(Z)
for f in (0, 1):
    th = fit(Z[fold != f], np.zeros(Z[fold != f].shape + (0,)), Y[fold != f]); S0[fold == f] = th[0] * Z[fold == f]
a0 = ev_auc(Y, S0); g0 = AUC(y, z0); g0b = np.array([AUC(y, z0, sample_weight=w) for w in WA])
print(f"clicked events {len(Y):,}; bag within {ev_auc(Y, Z).mean():.5f}; control within {a0.mean():.5f}; global {g0:.5f}", flush=True)
sets = {k: [k] for k in ["g_lpi", "g_lpi_rel", "g_exgrp", "g_exwin", "g_exgrp_c", "g_exwin_c", "g_nsame", "g_cosg",
                         "bilA_r4", "bilA_r8", "bilA_r12", "bilA_rfull",
                         "bilG_r4", "bilG_r8", "bilG_r12", "bilG_rfull", "bilold"]}
sets["Q23 lpi_rel+exwin+nsame"] = ["g_lpi_rel", "g_exwin", "g_nsame"]
sets["Q23 all 6"] = ["g_lpi", "g_lpi_rel", "g_exgrp", "g_exwin", "g_nsame", "g_cosg"]
sets["ex_cos (Q11, ref)"] = ["ex_cos"]
src = {**G, **B, **Q11}
for nm, ks in sets.items():
    Xf = np.stack([prep(src[k]) for k in ks], -1)          # (events, 10, p), all events
    X = Xf[ok]; S = np.empty_like(Z); zg = z0.reshape(-1, 10).copy(); ths = []
    for f in (0, 1):
        th = fit(Z[fold != f], X[fold != f], Y[fold != f]); ths.append(th)
        S[fold == f] = th[0] * Z[fold == f] + X[fold == f] @ th[1:]
        m = fold_all == f
        zg[m] = Zall[m] + Xf[m] @ (th[1:] / th[0])             # share-only shift, rescaled to the bag's logit units
    d = ev_auc(Y, S) - a0; bs = [np.average(d, weights=w) for w in W]
    zg = zg.ravel(); dg = np.array([AUC(y, zg, sample_weight=w) for w in WA]) - g0b
    print(f"  {nm:26s} theta/a {'/'.join(f'{t[1]/t[0]:+.3f}' for t in ths) if len(ks) == 1 else '-':15s} "
          f"dWithin {d.mean():+.5f} [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]  "
          f"dGlobal {AUC(y, zg) - g0:+.5f} [{np.percentile(dg, 2.5):+.5f}, {np.percentile(dg, 97.5):+.5f}]", flush=True)
