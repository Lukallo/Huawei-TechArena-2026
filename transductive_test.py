#!/usr/bin/env python3
"""Transductive signal beyond co-show (29 Oct). Eval has unlabelled impressions for 7 days after the cutoff. For the
VAL_DAY=4 rows, build label-free features from impressions AFTER the cutoff (train slates of days 4-7, labels never
read, plus eval slates), and test them in the small_levers.py residual setup against the slate arm:
  i_fut      item impressions after the cutoff / item impressions before it (exposure trend)
  i_fut_n    log item impressions after the cutoff
  ui_fut     times this user is shown this item again in a later event after the cutoff
  u_fut_ev   number of the user's events after the cutoff (activity, label-free)
  python transductive_test.py
"""
import numpy as np
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import pipeline as P

T, E, NI = P.T, P.E, P.NI; F32 = np.float32
c = P.T0 + 4 * P.DAY
R = np.load("data/spec/pt2tsn24_Rva.npy"); y = np.load("data/spec/pt2tsn24_yva.npy").astype(float)
X = np.load("data/spec/pt2tsn24_Xva.npy").astype(F32); base = np.load("data/spec/pt2tsn24_pva_lgb.npy")
S = dict(np.load("data/small_levers_slate_va.npz"))
u, it, ev = T["r_user"][R].astype(np.int64), T["r_item"][R].astype(np.int64), T["r_ev"][R]
pre = T["r_ts"] < c
fu = np.r_[T["r_user"][~pre], E["r_user"]].astype(np.int64); fi = np.r_[T["r_item"][~pre], E["r_item"]].astype(np.int64)
fe = np.r_[T["r_ev"][~pre], E["r_ev"] + len(T["e_ts"])]; fts = np.r_[T["r_ts"][~pre], E["r_ts"]]
n_pre = np.bincount(T["r_item"][pre], minlength=NI) + 1; n_fut = np.bincount(fi, minlength=NI)
F = {"i_fut": (n_fut / n_pre)[it], "i_fut_n": np.log1p(n_fut)[it]}
key = fu * NI + fi; rkey = u * NI + it; rts = T["r_ts"][R]
o = np.argsort(key, kind="stable"); ks, ts_s = key[o], fts[o]
lo, hi = np.searchsorted(ks, rkey, "left"), np.searchsorted(ks, rkey, "right")
F["ui_fut"] = np.array([(ts_s[a:b] > t).sum() for a, b, t in zip(lo, hi, rts)], F32)      # shown again later
uev = np.unique(np.c_[fu // 1, fe], axis=0)[:, 0]; F["u_fut_ev"] = np.bincount(uev, minlength=P.NU)[u].astype(F32)
for k, v in F.items():
    print(f"  {k:9s} alone AUC {roc_auc_score(y, v):.4f}  mean {np.mean(v):.3f}")
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
fold = (u * 2654435761 % 1000003) % 2; z0 = logit(base)
prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=8)
out = {}
F = {k: F[k] for k in ("i_fut", "i_fut_n")}   # ui_fut / u_fut_ev need a user's LATER events: eval users have one event, so they leak
for a, extra in {"slate": S, "slate+trans": {**S, **F}}.items():
    Xa = np.column_stack([X] + [np.asarray(extra[k], F32)[:, None] for k in sorted(extra)]); z = np.empty(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        z[te] = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 300).predict(Xa[te], raw_score=True) + z0[te]
    out[a] = z; print(f"  {a:12s} residual AUC {roc_auc_score(y, z):.5f}", flush=True)
uu, inv = np.unique(u, return_inverse=True); rng = np.random.default_rng(0)
wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(150)]
d = [roc_auc_score(y, out["slate+trans"], sample_weight=w) - roc_auc_score(y, out["slate"], sample_weight=w) for w in wts]
print(f"transductive on top of slate: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
