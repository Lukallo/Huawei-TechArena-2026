#!/usr/bin/env python3
"""box1 P1 kill test (Marsellus 20:41, tyler + box1): does the policy's EXPOSURE add taste information beyond the user's clicks?
Data: train slates with event ts < C4 only; item vectors V = shipped K24 C4 sphfit (unit, 8-d). Warm users = >= k + 3 clicked slate events < C4.
Per user, events in time order: the first k CLICKED events define the 'thin' state; inputs at that state:
  (a) Rocchio = unit mean V of those k clicked items;  (b) exposure = time-decayed (half-life 3 events) unit mean V of ALL items SHOWN in the
  user's events up to and including the NEXT event's slate (the 'current slate' the policy picked for the user's next event).
Target = unit mean V of the user's clicked items AFTER that next event. Ridge (alpha 1) per k on a random half of users (rng 0), read on the other
half: mean cosine(pred, target), (a)+(b) vs (a) alone [and (b) alone, record]. PASS bar (pre-registered by Marsellus): (b) adds >= +0.01 cos."""
import numpy as np
from sklearn.linear_model import Ridge
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
T = np.load("data/train.npz"); V = np.load("box/work/k24/sphfit_c1737676800_k24_lw.npy").astype(np.float64)
o = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o].reshape(-1, 10); y = T["r_click"][o].reshape(-1, 10)
ets, eu = T["e_ts"], T["e_user"]; pre = np.flatnonzero(ets < C4); pre = pre[np.lexsort((ets[pre], eu[pre]))]
GM = V[cand[np.flatnonzero(T["e_ts"] < C4)]].reshape(-1, V.shape[1]).mean(0)
un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
users, starts = np.unique(eu[pre], return_index=True); ends = np.r_[starts[1:], len(pre)]
for k in (1, 2, 5):
    A, B, Y = [], [], []
    for s, e in zip(starts, ends):
        evs = pre[s:e]; clicked = y[evs].max(1) > 0; ci = np.flatnonzero(clicked)
        if len(ci) < k + 3: continue
        kth = ci[k - 1]; nxt = kth + 1
        if nxt >= len(evs) - 1: continue
        fut = [cand[ev][y[ev] > 0][0] for ev in evs[nxt + 1:] if y[ev].max() > 0]
        if len(fut) < 2: continue
        a = un(np.mean([V[cand[evs[j]][y[evs[j]] > 0][0]] for j in ci[:k]], 0))
        w = 0.5 ** ((nxt - np.arange(nxt + 1)) / 3.0)                             # decay over the events 0..nxt
        b = (w[:, None] * (V[cand[evs[:nxt + 1]]].mean(1) - GM)).sum(0) / w.sum()   # RECORD variant: centred, unnormalised         # per-event mean of shown V, decayed
        A.append(a); B.append(b); Y.append(un(V[fut].mean(0)))
    A, B, Y = map(np.array, (A, B, Y)); n = len(Y); tr = np.random.default_rng(0).random(n) < 0.5
    cos = lambda P: float((un(P) * Y[~tr]).sum(1).mean())
    res = {}
    for nm, X in (("a", A), ("b", B), ("a+b", np.c_[A, B])):
        res[nm] = cos(Ridge(alpha=1.0).fit(X[tr], Y[tr]).predict(X[~tr]))
    print(f"k={k}: users {n:,} (test {(~tr).sum():,}) | cos (a) Rocchio {res['a']:.4f} | (b) exposure {res['b']:.4f} | (a)+(b) {res['a+b']:.4f} "
          f"| gain of (b) over (a) {res['a+b'] - res['a']:+.4f} -> {'PASS' if res['a+b'] - res['a'] >= 0.01 else 'fail'} | raw cos(a, target) {float((A[~tr] * Y[~tr]).sum(1).mean()):.4f}", flush=True)
