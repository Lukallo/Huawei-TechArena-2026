#!/usr/bin/env python3
"""R144 (Lee 01:12, item 2): shape of the taste term in an 11-way MNL with outside option. RecSim NG's default affinity is 2 - ||u - v||,
on unit vectors 2 - sqrt(2 - 2 cos): a CONCAVE function of cos. Compare, by held-out slate likelihood and within-event AUC:
  lin   beta * cos                    rec   beta * (2 - sqrt(2 - 2 cos))          pow_p beta * (1 - (1 - s)^p) / p, s = (1 + cos) / 2
(p = 1 is linear in cos; p < 1 concave; p > 1 convex). Each shape gets its own (beta, outside constant c), fitted by maximum likelihood
on events of days 1-2 (t < T0 + 3 d) and scored on day-3 events (T0 + 3 d <= t < C4); all inputs < C4.
Taste: Rocchio user u = unit mean of the K24 production sphere vectors (box/work/k24/sphfit_c<C4>_k24_lw.npy) of the user's clicks
< the scored event's day cutoff (history entries + train clicks), item v from the same file; users with no clicks before excluded.
  python box/box5_r144_shape.py
"""
import numpy as np
from scipy.optimize import minimize

T0, DAY, NI, NU = 1737331200, 86400, 50000, 54456; C4 = T0 + 4 * DAY
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
V = np.load(f"box/work/k24/sphfit_c{C4}_k24_lw.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True)
o = np.argsort(T["r_ev"], kind="stable"); I = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10).astype(float)
ets, eu = T["e_ts"], T["e_user"].astype(np.int64)
hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))].astype(np.int64)
hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], E["h_ts"]]
ck = T["r_click"] == 1; cu = np.r_[hu, T["r_user"][ck].astype(np.int64)]; ci = np.r_[hi, T["r_item"][ck].astype(np.int64)]; ct = np.r_[ht, ets[T["r_ev"][ck]]]


def cosines(ev, cut):
    m = ct < cut; S = np.zeros((NU, V.shape[1])); np.add.at(S, cu[m], V[ci[m]]); n = np.linalg.norm(S, axis=1)
    U = S / np.maximum(n, 1e-12)[:, None]; has = n > 0
    keep = ev[has[eu[ev]]]; return keep, np.einsum("ed,ekd->ek", U[eu[keep]], V[I[keep]])


sets = {}
for name, lo, hi_, cut in (("fit", T0 + DAY, T0 + 3 * DAY, None), ("test", T0 + 3 * DAY, C4, None)):
    parts = []
    for d in range(1, 4):
        c = T0 + d * DAY; ev = np.flatnonzero((ets >= max(lo, c)) & (ets < min(hi_, c + DAY)))
        if len(ev):
            parts.append(cosines(ev, c))
    sets[name] = (np.concatenate([p[0] for p in parts]), np.vstack([p[1] for p in parts]))
    print(f"{name}: {len(sets[name][0]):,} events, cos mean {sets[name][1].mean():.3f}", flush=True)


def shape(cs, kind, p=1.0):
    if kind == "lin":
        return cs
    if kind == "rec":
        return 2 - np.sqrt(np.clip(2 - 2 * cs, 0, None))
    s = (1 + cs) / 2; return (1 - (1 - s) ** p) / p


def nll(th, X, Yv):
    z = th[0] * X; m = np.maximum(z.max(1, keepdims=True), th[1]); e = np.exp(z - m); den = e.sum(1) + np.exp(th[1] - m[:, 0])
    pc = (Yv * (z - m - np.log(den)[:, None])).sum(1); pn = (th[1] - m[:, 0] - np.log(den)) * (Yv.sum(1) == 0)
    return -(pc + pn).mean()


def wauc(X, Yv):
    m = Yv.sum(1) == 1; S = X[m]; Yc = Yv[m]; ps = (S * Yc).sum(1, keepdims=True)
    return float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9)


ef, Cf = sets["fit"]; et, Ct = sets["test"]; Yf, Yt = Y[ef], Y[et]
arms = [("lin", 1.0), ("rec", 1.0)] + [("pow", p) for p in (0.25, 0.5, 0.75, 1.5, 2.0, 3.0)]
for kind, p in arms:
    Xf, Xt = shape(Cf, kind, p), shape(Ct, kind, p)
    r = minimize(nll, [3.0, 1.0], args=(Xf, Yf), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-8, "maxiter": 2000})
    print(f"{kind}{'' if kind != 'pow' else f' p={p}'}: beta {r.x[0]:.3f} c {r.x[1]:.3f}; fit NLL {r.fun:.5f}; TEST NLL {nll(r.x, Xt, Yt):.5f}; "
          f"test within-event AUC {wauc(Xt, Yt):.4f}", flush=True)
