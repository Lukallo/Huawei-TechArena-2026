#!/usr/bin/env python3
"""box4 Zed audit F2 (Marsellus 19:03): LAG x FRAME-AGE confound, on the K24 C3 cache (box/work/k24 c3_*: training frames C1, C2;
scored = first events in [C3, C7), lag 0-96 h). Production-like LightGBM = pipeline.py fit_bag settings (BAG_CFGS[:2] x seeds 301 / 302,
FIXED 1500 / 1200 rounds, backbone logit(postU_pclick)), three arms:
  a  as is
  b  without the lag columns hrs_since_cut, u_since_last_imp_h
  c  as is + frame_day (training row = its frame's cut day 1 / 2; scored rows = 3, i.e. one past the last training frame, the C3 analogue
     of eval's 7 in the final build)
Read (record): AUC overall and on the >= 48 h lag slice, plus 24-48 h and < 24 h.   ARM=a|b|c N_THREADS=30 python box/box4_f2_lag.py
"""
import os, time
import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
ARM = os.environ["ARM"]; NT = int(os.environ.get("N_THREADS", 30)); D = "box/work/k24/"; DAY, T0 = 86400, 1737331200; C3 = T0 + 3 * DAY
cols = open(D + "c3_cols.txt").read().split(); jb = cols.index("postU_pclick")
Xtr = np.load(D + "c3_Xtr.npy"); ytr = np.load(D + "c3_ytr.npy"); Rtr = np.load(D + "c3_Rtr.npy")
Xte = np.load(D + "c3_Xva.npy"); yte = np.load(D + "c3_yva.npy"); Rte = np.load(D + "c3_Rva.npy")
T = np.load("data/train.npz"); ets_tr = T["e_ts"][T["r_ev"][Rtr]]; lag = (T["e_ts"][T["r_ev"][Rte]] - C3) / 3600
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
init_tr, init_te = lg(Xtr[:, jb]).astype(np.float64), lg(Xte[:, jb]).astype(np.float64)
if ARM == "b":
    keep = [i for i, c in enumerate(cols) if c not in ("hrs_since_cut", "u_since_last_imp_h")]; Xtr, Xte = Xtr[:, keep], Xte[:, keep]; cols = [cols[i] for i in keep]
if ARM == "c":
    frame = np.r_[0, np.cumsum(np.diff(ets_tr) < 0)]; assert frame.max() == 1, frame.max()
    Xtr = np.hstack([Xtr, (frame + 1)[:, None].astype(np.float32)]); Xte = np.hstack([Xte, np.full((len(Xte), 1), 3, np.float32)]); cols = cols + ["frame_day"]
log(f"arm {ARM}: train {Xtr.shape}, test {Xte.shape}")
d = lgb.Dataset(Xtr, ytr, feature_name=cols, free_raw_data=False, params={"feature_pre_filter": False}); d.set_init_score(init_tr)
rk = np.zeros(len(Xte))
for cf in (dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=1500),
           dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, n=1200)):
    cf = dict(cf); n = cf.pop("n")
    for s in (301, 302):
        prm = dict(dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=NT, seed=s), **cf)
        rk += rankdata(lgb.train(prm, d, n).predict(Xte, raw_score=True) + init_te); log(f"  {cf} seed {s}")
p = rk / rk.max(); np.save(f"box/work/f2_c3_arm{ARM}.npy", p)
for nm, m in (("overall", np.ones(len(p), bool)), ("<24h", lag < 24), ("24-48h", (lag >= 24) & (lag < 48)), (">=48h", lag >= 48)):
    print(f"F2 arm {ARM} {nm:8s} rows {m.sum():>7,}  AUC {roc_auc_score(yte[m], p[m]):.5f}", flush=True)
