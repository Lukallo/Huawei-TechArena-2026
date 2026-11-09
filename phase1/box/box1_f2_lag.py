#!/usr/bin/env python3
"""box1 F2 (Zed audit, Marsellus 19:03): LAG x FRAME-AGE confound on the K24 c3 cache (trained on frames C1, C2; scores the first event per
user after C3 = days 3-6, 501,550 rows; box3_c3_rows = its day-3 subset). Production-like LightGBM = pipeline BAG_CFGS[0]
(31 leaves, min_data 1000, ff 0.4, lr 0.03, 1500 rounds), seeds 0,1,2 averaged (rank-free mean of probabilities).
  ARM a: as is (140 cols).  ARM b: without the lag cols hrs_since_cut, u_since_last_imp_h.  ARM c: as is + frame_day (training rows = their
  frame's cut day 1 / 2; scored side = 7, as eval is scored from the latest frame).
Read: AUC overall and by hrs_since_cut slice (<24, 24-48, >=48), b - a and c - a with 4 house event halves (rng 0) of the scored rows."""
import os, sys, time
import lightgbm as lgb, numpy as np
from sklearn.metrics import roc_auc_score as A
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
ARM = sys.argv[1]; NT = int(os.environ.get("NT", 30)); PRE = os.environ.get("PRE", "c3_"); VD = {"c3_": 3, "v_": 4, "d6_": 6}[PRE]
T0, DAY = 1737331200, 86400; C = lambda d: T0 + d * DAY
T = np.load("data/train.npz"); ets, eu, r_ev = T["e_ts"], T["e_user"].astype(np.int64), T["r_ev"]
def first_events(c, end):
    m = np.where((ets >= c) & (ets < end))[0]; _, f = np.unique(eu[m], return_index=True); return m[f]
def rows_of(evs):
    sel = np.zeros(len(ets), bool); sel[evs] = True; rr = np.where(sel[r_ev])[0]; return rr[np.argsort(r_ev[rr], kind="stable")]
Rt = np.load(f"box/work/k24/{PRE}Rtr.npy"); DS = list(range(1, VD)); seg = [rows_of(np.union1d(first_events(C(d), C(VD)), np.where((ets >= C(d)) & (ets < C(d) + DAY))[0])) for d in DS]
assert (np.concatenate(seg) == Rt).all(), "frame reconstruction != Rtr"
fday = np.concatenate([np.full(len(s), d, np.float32) for s, d in zip(seg, DS)])
cols = open(f"box/work/k24/{PRE}cols.txt").read().split(); Xt = np.load(f"box/work/k24/{PRE}Xtr.npy", mmap_mode="r"); yt = np.load(f"box/work/k24/{PRE}ytr.npy")
Xv = np.load(f"box/work/k24/{PRE}Xva.npy"); yv = np.load(f"box/work/k24/{PRE}yva.npy")
keep = [i for i, c in enumerate(cols) if not (ARM == "b" and c in ("hrs_since_cut", "u_since_last_imp_h"))]
Xtr = np.asarray(Xt[:, keep], np.float32); Xva = Xv[:, keep].astype(np.float32)
if ARM == "c": Xtr = np.c_[Xtr, fday]; Xva = np.c_[Xva, np.full(len(Xva), 7, np.float32)]
say(f"arm {ARM}: train {Xtr.shape}, score {Xva.shape}")
P = []
for s in range(3):
    prm = dict(objective="binary", num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, bagging_fraction=0.8, bagging_freq=1,
               verbose=-1, num_threads=NT, seed=s)
    P.append(lgb.train(prm, lgb.Dataset(Xtr, yt), 1500).predict(Xva)); say(f"seed {s}: AUC {A(yv, P[-1]):.5f}")
p = np.mean(P, 0); os.makedirs("box/work/f2", exist_ok=True); np.save(f"box/work/f2/arm_{ARM}{'' if PRE == 'c3_' else '_' + PRE.rstrip('_')}.npy", p)
say(f"arm {ARM} 3-seed AUC {A(yv, p):.6f}")
