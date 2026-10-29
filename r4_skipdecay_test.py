#!/usr/bin/env python3
"""Round 4, test H-DECAY: per-(user, item) exposure state with time decay (satiation after being shown).

The pipeline has counts (ui_imp, ui_clk) but no timing of earlier exposures of the same item to the same user.
Here: hours since the item was last shown to this user, exponentially decayed exposure counts (half-lives 12 h and
72 h, the ones the ACTOR-ALCHEMIST FreshMF uses), skips since the user last clicked the item, and hours since that
click. All from pre-cutoff train slates and the click log before the event, so every input exists for eval rows.

Diagnostic first (train days 1-6, rows already shown to the user before): click rate by hours since last exposure,
split by whether that exposure was clicked. Then the residual LightGBM frame of r4_lean_test.py.

  N_THREADS=4 python r4_skipdecay_test.py
"""
import os

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

T0, DAY = 1737331200, 86400
c = T0 + 4 * DAY
F32 = np.float32
T = np.load("data/train.npz")
NI = 50000
r_ev, y_all = T["r_ev"], T["r_click"].astype(np.int8)
r_user, r_item = T["r_user"].astype(np.int64), T["r_item"].astype(np.int64)
r_ts = T["e_ts"][r_ev]

# previous exposure of the same (user, item) pair, by time
pair = r_user * NI + r_item
o = np.lexsort((r_ts, pair))
ps, ts_s, y_s = pair[o], r_ts[o], y_all[o]
same = np.r_[False, ps[1:] == ps[:-1]]
prev_gap = np.full(len(o), np.nan); prev_gap[same] = (ts_s[1:] - ts_s[:-1])[same[1:]] / 3600
prev_clk = np.zeros(len(o), np.int8); prev_clk[same] = y_s[:-1][same[1:]]
# decayed counts of earlier exposures (recursive), and skips since the last click of the pair
d12 = np.zeros(len(o)); d72 = np.zeros(len(o)); skips = np.zeros(len(o))
idx = np.nonzero(same)[0]
for k in idx:   # rows of a pair are consecutive; only ~1% of rows have a predecessor
    g = (ts_s[k] - ts_s[k - 1]) / 3600
    d12[k] = (d12[k - 1] + 1) * 0.5 ** (g / 12)
    d72[k] = (d72[k - 1] + 1) * 0.5 ** (g / 72)
    skips[k] = 0 if y_s[k - 1] else skips[k - 1] + 1
inv = np.empty_like(o); inv[o] = np.arange(len(o))
G = {"ui_prev_gap_h": prev_gap[inv], "ui_prev_clk": prev_clk[inv].astype(np.float64), "ui_dec12": d12[inv],
     "ui_dec72": d72[inv], "ui_skips_since_clk": skips[inv]}

# diagnostic: CTR of re-exposed rows by gap since the previous exposure, previous outcome skip vs click
m = same[inv] & (r_ts >= T0 + DAY)
print(f"re-exposed rows {m.sum():,} of {len(m):,}")
for pc in (0, 1):
    mm = m & (G["ui_prev_clk"] == pc)
    print(f" previous exposure {'clicked' if pc else 'skipped'}: rows {mm.sum():,}")
    for lo, hi in ((0, 6), (6, 24), (24, 72), (72, 1e9)):
        k = mm & (G["ui_prev_gap_h"] >= lo) & (G["ui_prev_gap_h"] < hi)
        print(f"   gap [{lo},{hi}) h: rows {k.sum():7,d}  CTR {y_all[k].mean():.4f}")

R = np.load("data/spec/pt2tsn24_Rva.npy"); y = np.load("data/spec/pt2tsn24_yva.npy").astype(np.float64)
X = np.load("data/spec/pt2tsn24_Xva.npy", mmap_mode="r"); base = np.load("data/spec/pt2tsn24_pva_lgb.npy")
# validation targets are first events at/after the cutoff, so every earlier exposure is pre-cutoff
F = {k: v[R] for k, v in G.items()}
F["ui_prev_gap_h"] = np.nan_to_num(F["ui_prev_gap_h"], nan=-1.0)
print("val rows re-exposed:", int((F["ui_prev_gap_h"] >= 0).sum()))

logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
users = r_user[R]; fold = (users * 2654435761 % 1000003) % 2
prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=int(os.environ.get("N_THREADS", 4)))
z0 = logit(base); Xb = np.asarray(X, dtype=F32); out = {}
for a, names in {"none": [], "decay": list(F)}.items():
    Xa = np.column_stack([Xb] + [F[k].astype(F32)[:, None] for k in names]) if names else Xb
    z = np.empty(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        mdl = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 300)
        z[te] = mdl.predict(Xa[te], raw_score=True) + z0[te]
    out[a] = z
    print(f"  {a:6s} residual AUC {roc_auc_score(y, z):.5f}  (base {roc_auc_score(y, base):.5f})", flush=True)
uu, iv = np.unique(users, return_inverse=True); rng = np.random.default_rng(0)
wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[iv] for _ in range(150)]
d = [roc_auc_score(y, out["decay"], sample_weight=w) - roc_auc_score(y, out["none"], sample_weight=w) for w in wts]
print(f"decay vs none: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
