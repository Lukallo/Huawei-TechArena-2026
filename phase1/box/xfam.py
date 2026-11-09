#!/usr/bin/env python3
"""Box family builder: a GBDT bag on a pipeline.py feature cache + exposure columns (r5b_expo.py) with Q28-length
training (about 440 rounds), with switches that make decorrelated siblings. Our own cache format (pipeline.py CACHE_X=1).

  python box/xfam.py --name NAME --mode val   --data data_X --pre s4x_   [switches]
  python box/xfam.py --name NAME --mode final --data data_X              [same switches]

val reads {data}/{pre}{Xtr,ytr,Rtr,Xva,yva,Rva}.npy + {pre}cols.txt (pipeline.py VAL_DAY=4 CACHE_X=1 CACHE_PRE=pre,
CACHE_ONLY=1 skips its own LightGBM) and writes data/box/NAME_va.npy + NAME_Rva.npy (gate.py --val/--val-rows).
final reads {data}/final_{Xtr,ytr,Rtr,Xev,Rev}.npy + final_cols.txt (CACHE_X=1 CACHE_ONLY=1 ... final) and writes
data/box/NAME_ev.npy + NAME_Rev.npy (gate.py keep --ev/--ev-rows). Use the same switches for both modes.

Switches:
  --drop G1,G2   drop feature groups (names in GROUPS below) or raw regexes; the leaky SLATE _all columns always go
  --pop P        training rows: all | first (each user's first event per cutoff, the eval setup) | late24 / late48
                 (events >= 24/48 h after their cutoff) | firstlate24 (both)
  --no-expo      no exposure columns          --no-backbone   no logit(postU_pclick) init score
  --rounds 440   rounds per bag member (final x1.1)   --seeds 1,2   --cfgs 0,1 (BAG_CFGS indices)
Leak rule: exposure features use only impressions before each row's cutoff plus the scored slate (r5b_expo.py).
"""
import argparse
import os
import re
import sys
import time

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r5b_expo import exposure_feats, first_event_mask  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--mode", choices=["val", "final"], required=True)
ap.add_argument("--data", default="data"); ap.add_argument("--pre", default="")
ap.add_argument("--drop", default=""); ap.add_argument("--pop", default="all")
ap.add_argument("--no-expo", action="store_true"); ap.add_argument("--no-backbone", action="store_true")
ap.add_argument("--rounds", type=int, default=440); ap.add_argument("--seeds", default="1,2")
ap.add_argument("--cfgs", default="0,1"); ap.add_argument("--threads", type=int, default=16)
a = ap.parse_args()

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
DAY, T0 = 86400, 1737331200; F32 = np.float32
GROUPS = {  # feature groups of pipeline.py's cache (see data/*cols.txt)
    "svd": r"^(svd_|i_svd)", "ft": r"^ft_", "sph": r"^sph_", "post": r"^(post|u_noclick|u_oe_|u_exp_)",
    "mf": r"^mf_", "rates": r"^(i_imp|i_clk|i_ctr|u_imp|u_clk|u_ctr|ui_imp|ui_clk|itb_|i_lc|u_lc|ui_lc|i_nusers|u_since)",
    "hist": r"^(h_|in_hist|is_last|tr_|pop_vs_hist)", "slate": r"^(pool_cos|cooc_cos)",
    "taste": r"^(svd_|i_svd|ft_|sph_|mf_)", "ev": r"_(evmax|evlse|evmean)$", "rel": r"_(dmax|rk)$",
}
CFGS = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03),
        dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02),
        dict(num_leaves=15, min_data_in_leaf=3000, feature_fraction=0.5, learning_rate=0.02),
        dict(num_leaves=127, min_data_in_leaf=200, feature_fraction=0.7, learning_rate=0.03)]
os.makedirs("data/box", exist_ok=True)
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
r_ts = T["e_ts"][T["r_ev"]]
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))

D, pre = a.data, (a.pre if a.mode == "val" else "final_")
Xtr = np.load(f"{D}/{pre}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{D}/{pre}ytr.npy"); Rtr = np.load(f"{D}/{pre}Rtr.npy")
cols = open(f"{D}/{pre}cols.txt").read().split()
if a.mode == "val":
    Xte = np.load(f"{D}/{pre}Xva.npy", mmap_mode="r"); Rte = np.load(f"{D}/{pre}Rva.npy"); yte = np.load(f"{D}/{pre}yva.npy")
    c_te = T0 + 4 * DAY; te_u, te_i, te_ts = T["r_user"][Rte], T["r_item"][Rte], r_ts[Rte]; scale = 1.0
else:
    Xte = np.load(f"{D}/final_Xev.npy", mmap_mode="r"); Rte = np.load(f"{D}/final_Rev.npy"); yte = None
    c_te = T0 + 7 * DAY; te_u, te_i, te_ts = E["r_user"][Rte], E["r_item"][Rte], E["e_ts"][E["r_ev"][Rte]]; scale = 1.1

# training blocks: one per daily cutoff, concatenated in cutoff order (pipeline.py main)
ets = r_ts[Rtr]
blk = np.zeros(len(Rtr), int)
for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
    blk[s:] = b + 1
assert (ets >= T0 + blk * DAY).all(), "a training row lies before its block's cutoff"

# feature selection
drop_re = [GROUPS.get(g, g) for g in a.drop.split(",") if g] + [r"^(pool_cos|cooc_cos)_all"]
keep = [j for j, cname in enumerate(cols) if not any(re.search(r, cname) for r in drop_re)]
cb = cols.index("postU_pclick")
say(f"{a.name} {a.mode}: {len(keep)}/{len(cols)} columns kept (dropped {sorted(set(cols) - {cols[j] for j in keep})[:12]}...)")

# training population
first = np.zeros(len(Rtr), bool)
for d in np.unique(blk):
    m = np.flatnonzero(blk == d)
    first[m] = first_event_mask(T["r_user"][Rtr[m]], ets[m])
delay = ets - (T0 + blk * DAY)
pops = {"all": np.ones(len(Rtr), bool), "first": first, "late24": delay >= DAY, "late48": delay >= 2 * DAY,
        "firstlate24": first & (delay >= DAY)}
sel = np.flatnonzero(pops[a.pop])
say(f"pop {a.pop}: {len(sel):,} of {len(Rtr):,} training rows, ctr {ytr[sel].mean():.4f}")


def expo(c, u, i, ts):
    m = r_ts < c
    return exposure_feats(T["r_user"][m], T["r_item"][m], u, i, first_event_mask(u, ts))


if a.no_expo:
    Ftr = np.zeros((len(Rtr), 0), F32); Fte = np.zeros((len(Rte), 0), F32); names = []
else:
    F = expo(c_te, te_u, te_i, te_ts); names = sorted(F); Fte = np.column_stack([F[k] for k in names]).astype(F32); del F
    Ftr = np.zeros((len(Rtr), len(names)), F32)
    for d in np.unique(blk):
        m = blk == d; rr = Rtr[m]
        F = expo(T0 + d * DAY, T["r_user"][rr], T["r_item"][rr], r_ts[rr])
        Ftr[m] = np.column_stack([F[k] for k in names]); del F
        say(f"  exposure features, cutoff day {d}")


class Seq(lgb.Sequence):  # streams the memory-mapped cache through LightGBM (only the kept rows and columns)
    def __init__(self, X, F, rows):
        self.X, self.F, self.rows, self.batch_size = X, F, rows, 200000

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        if isinstance(idx, (int, np.integer)):
            return np.r_[np.asarray(self.X[r])[keep], self.F[r]].astype(np.float64)
        return np.hstack([np.asarray(self.X[r], dtype=F32)[:, keep], self.F[r]])


init_tr = None if a.no_backbone else logit(np.asarray(Xtr[sel, cb], dtype=np.float64))
dtr = lgb.Dataset(Seq(Xtr, Ftr, sel), ytr[sel], init_score=init_tr, free_raw_data=True,
                  params={"num_threads": a.threads, "verbose": -1})
dtr.construct()
XT = np.hstack([np.asarray(Xte, dtype=F32)[:, keep], Fte])
init_te = 0.0 if a.no_backbone else logit(np.asarray(Xte[:, cb], dtype=np.float64))
rk = np.zeros(len(XT)); n = int(a.rounds * scale)
for ci in map(int, a.cfgs.split(",")):
    for seed in map(int, a.seeds.split(",")):
        prm = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                   num_threads=a.threads, seed=seed, **CFGS[ci])
        z = lgb.train(prm, dtr, n).predict(XT, raw_score=True) + init_te
        rk += rankdata(z)
        msg = f"  cfg {ci} seed {seed}: {n} rounds"
        if yte is not None:
            msg += f", single {roc_auc_score(yte, z):.5f}, bag so far {roc_auc_score(yte, rk):.5f}"
        say(msg)
p = rk / rk.max()
if a.mode == "val":
    np.save(f"data/box/{a.name}_va.npy", p); np.save(f"data/box/{a.name}_Rva.npy", Rte)
    say(f"VAL {a.name} bag AUC {roc_auc_score(yte, p):.5f} -> data/box/{a.name}_va.npy")
    print(f"next: python box/gate.py gate --name {a.name} --val data/box/{a.name}_va.npy --val-rows data/box/{a.name}_Rva.npy")
else:
    np.save(f"data/box/{a.name}_ev.npy", p); np.save(f"data/box/{a.name}_Rev.npy", Rte)
    say(f"FINAL {a.name}: data/box/{a.name}_ev.npy ({len(p):,} rows)")
