#!/usr/bin/env python3
"""Round-6 A6 / Q17 step 3: is the VAL_DAY=4 team greedy mis-weighted for eval volume?
Val events are re-weighted so the distribution of the user's pre-cutoff impression count (log2 bins) matches eval's
(eval: all train impressions, cutoff day 7; val: impressions before day 4). Caruana is run unweighted and weighted on
the same 2x2 event folds (as r5b_team_greedy.py), and both blends are scored on the held-out fold with the eval-like
(weighted) AUC and plain AUC. Pass (Q17): weighted greedy >= +0.0002 weighted held-out AUC on all folds.
Label-free weights: impression counts only (no clicks read), pre-cutoff rows only.
"""
import os

import numpy as np
from sklearn.metrics import roc_auc_score

src = open("r6_team_greedy.py", encoding="utf-8").read()
exec(src[:src.index("lst = lambda k")])                        # same family pool and row alignment as the greedy
DROP = [s for s in os.environ.get("DROP", "").split(",") if s]
for n in [n for n in fams if any(n.startswith(d) for d in DROP)]:
    del fams[n]
names = list(fams); Xva = np.column_stack([rk(fams[n][0]) for n in names]); del fams
T = dict(np.load(f"{D}/train.npz")); r_ts = T["e_ts"][T["r_ev"]]; DAY, T0 = 86400, 1737331200
nimp_va = np.bincount(T["r_user"][r_ts < T0 + 4 * DAY], minlength=60000)
nimp_ev = np.bincount(T["r_user"], minlength=60000)               # eval cutoff is the end of train: every train row
u_va = T["r_user"][mR[keep]].reshape(-1, 10)[:, 0]
u_ev = E["e_user"]                                                 # one eval event per user
b = lambda n: np.minimum(np.floor(np.log2(n + 1)).astype(int), 14)
bv, be = b(nimp_va[u_va]), b(nimp_ev[u_ev])
pv = np.bincount(bv, minlength=15) / len(bv); pe = np.bincount(be, minlength=15) / len(be)
wbin = np.where(pv > 0, pe / np.maximum(pv, 1e-12), 0)
print("log2 n_imp bins: val share", np.round(pv, 3), "\n                  eval share", np.round(pe, 3),
      "\n                  weight", np.round(wbin, 2), flush=True)
w_ev = wbin[bv]; sw = np.repeat(w_ev, 10)
print(f"effective sample size {w_ev.sum() ** 2 / (w_ev ** 2).sum() / len(w_ev):.2f} of {len(w_ev):,} events", flush=True)


def caruana(X, yy, ww, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        best = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1), sample_weight=ww))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt


nE = len(y) // 10; rng = np.random.default_rng(0); res = {k: [] for k in ("uw_w", "w_w", "uw_plain", "w_plain")}
for rep in range(2):
    half = np.repeat(rng.random(nE) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr
        wu = caruana(Xva[tr], y[tr], None); ww = caruana(Xva[tr], y[tr], sw[tr])
        for nm, wt in (("uw", wu), ("w", ww)):
            p = Xva[te] @ wt / wt.sum()
            res[f"{nm}_w"].append(roc_auc_score(y[te], p, sample_weight=sw[te])); res[f"{nm}_plain"].append(roc_auc_score(y[te], p))
        print("  fold: unweighted", {n: int(c) for n, c in zip(names, wu) if c}, "\n        weighted  ",
              {n: int(c) for n, c in zip(names, ww) if c},
              f"\n        weighted held-out AUC uw {res['uw_w'][-1]:.5f} w {res['w_w'][-1]:.5f}; plain uw {res['uw_plain'][-1]:.5f} w {res['w_plain'][-1]:.5f}", flush=True)
d = np.array(res["w_w"]) - np.array(res["uw_w"]); d2 = np.array(res["w_plain"]) - np.array(res["uw_plain"])
print(f"weighted greedy vs unweighted, eval-weighted held-out AUC {d.mean():+.5f} folds {np.round(d, 5)}; plain AUC {d2.mean():+.5f} folds {np.round(d2, 5)}")
print("Q17 step 3", "PASS" if (d >= 2e-4).all() else "FAIL", "(needs >= +0.0002 on all folds)")
