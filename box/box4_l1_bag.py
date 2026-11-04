#!/usr/bin/env python3
"""box4 L1 (c17fab78 / db69aee4): ARM and paired CONTROL on one L1 twin cache = pipeline.py's fit_bag as shipped, verbatim settings:
BAG_CFGS[:2] x NSEED 2 (seeds PIPE_SEED*100 + 1, + 2 = 301, 302), FIXED rounds 1500 / 1200 (x 1.1 in final mode, as pipeline.py final),
objective binary, bagging 0.8 / 1, lambda_l2 10, backbone init_score = logit(postU_pclick) on train and test, rank-average / max.
  ARM     = all training rows of the twin cache
  CONTROL = the same with the duplicate rows dropped (Rtr >= n_real_rows of the real train.npz, l1_twin.json)
Scored frame = the twin cache's own test frame; asserted to hold ONLY real rows, equal to the real K24 cache's rows.
  LEG=4|6|7 N_THREADS=24 python box/box4_l1_bag.py   -> box/work/l1/tw{L}/l1_{arm,ctl}_{va|d6|ev}.npy (+ the row file)
"""
import json
import os
import time

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata

t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
LEG = int(os.environ["LEG"]); W = f"box/work/l1/tw{LEG}"; NT = int(os.environ.get("N_THREADS", 24))
J = json.load(open(f"{W}/l1_twin.json")); NR = J["n_real_rows"]
PRE, TE, RTE, SCALE, TAG = {4: ("v_", "v_Xva", "v_Rva", 1.0, "va"), 6: ("d6_", "d6_Xva", "d6_Rva", 1.0, "d6"),
                            7: ("final_", "final_Xev", "final_Rev", 1.1, "ev")}[LEG]
BAG_CFGS = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=1500),
            dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, n=1200)]   # pipeline.py:770-771
SEEDS = (301, 302)   # PIPE_SEED 3 -> s0 = 300

cols = open(f"{W}/{PRE}cols.txt").read().split(); jb = cols.index("postU_pclick")
Xtr = np.load(f"{W}/{PRE}Xtr.npy"); ytr = np.load(f"{W}/{PRE}ytr.npy"); Rtr = np.load(f"{W}/{PRE}Rtr.npy")
Xte = np.load(f"{W}/{TE}.npy"); Rte = np.load(f"{W}/{RTE}.npy")
cols0 = list(cols)
# L1-noU (Pumpkin tip c, box4 8763d3db): DROPU=1 removes the 17 user-rate / own-history columns (arm and control alike)
UCOLS = ["u_imp", "u_clk", "u_ctr", "u_ctr2", "u_since_last_imp_h", "u_lc_all", "u_noclick_util", "u_oe_k2", "u_oe_k5", "u_exp_clicks",
         "h_len", "h_since_last_h", "h_n_1d", "h_span_h", "h_uniq_ratio", "h_pop_mean", "h_same_tb_frac"]
DROPU = os.environ.get("DROPU") == "1"; PFX = "l1nou" if DROPU else "l1"
# the scored frame holds only REAL rows, identical to the real K24 cache's
assert int(Rte.max()) < NR, "a duplicate row in the scored frame"
real = {4: "box/work/k24/v_Rva.npy", 6: "box/work/k24/d6_Rva.npy", 7: "box/work/k24/final_Rev.npy"}[LEG]
assert np.array_equal(np.load(real), Rte), f"test rows != {real}"
if LEG == 6:
    assert np.array_equal(np.sort(Rte), np.sort(np.load("../box4_r98/d6/box5_d6_rows.npy"))), "d6 rows != box5_d6_rows"
assert open(f"{W}/{PRE}cols.txt").read() == open(f"box/work/k24/{PRE}cols.txt").read(), "columns != real K24 cache"
aug = Rtr >= NR
log(f"leg {LEG}: train rows {len(Rtr):,} ({aug.sum():,} duplicate = {aug.mean():.3%}), test {len(Rte):,}, cols {len(cols)}")

lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
init_te = lg(Xte[:, jb]).astype(np.float64); init_tr_all = lg(Xtr[:, jb]).astype(np.float64)   # backbone from postU before any column drop
if DROPU:
    keepc = [i for i, c in enumerate(cols) if c not in UCOLS]; assert len(cols) - len(keepc) == len(UCOLS), "a user column is missing"
    Xtr, Xte = Xtr[:, keepc], Xte[:, keepc]; cols = [cols[i] for i in keepc]; log(f"DROPU: {len(UCOLS)} user columns removed -> {len(cols)}")


def bag(keep, name):
    X, y = Xtr[keep], ytr[keep]
    d = lgb.Dataset(X, y, feature_name=cols, free_raw_data=False, params={"feature_pre_filter": False}); d.set_init_score(init_tr_all[keep])
    rk = np.zeros(len(Xte))
    for cf in BAG_CFGS:
        cf = dict(cf); n = int(cf.pop("n") * SCALE)
        for s in SEEDS:
            prm = dict(dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=NT, seed=s), **cf)
            m = lgb.train(prm, d, n); rk += rankdata(m.predict(Xte, raw_score=True) + init_te)
            log(f"  {name}: {cf} seed {s}, {n} rounds")
    out = rk / rk.max(); np.save(f"{W}/{PFX}_{name}_{TAG}.npy", out); return out


which = os.environ.get("WHICH", "arm,ctl").split(",")
if "arm" in which:
    bag(np.ones(len(Rtr), bool), "arm")
if "ctl" in which:
    bag(~aug, "ctl")
np.save(f"{W}/l1_R{TAG}.npy", Rte)
log(f"L1_BAG_DONE leg {LEG} ({which})")
