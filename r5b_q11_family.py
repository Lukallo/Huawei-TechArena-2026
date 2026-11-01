#!/usr/bin/env python3
"""Q11 production family: tsf K24 GBDT bag + exposure-space features (r5b_expo.py), from the existing caches
(no 6.6 GB pipeline rebuild). Same bag as pipeline.fit_bag (BAG_CFGS[:2] x seeds 1,2, rank average, backbone
init_score = logit(postU_pclick), final rounds x1.1).

  MODE=val   python r5b_q11_family.py   # data/spec/pt2tsn24_* -> data/pt2tsx24e_pva_bag.npy (+ control pt2tsx24c_)
  MODE=final python r5b_q11_family.py   # data/final_* (tsn24 final cache) -> data/l1/tsfx24e_ev.npy
  VAL_DIR=data/spec VAL_PRE=pt2tsn24_ VAL_DAY=4 TAG=tsx24   val cache, its test cutoff day and the output tag
                                    (data/pt2{TAG}e_*, control data/pt2{TAG}c_*); defaults = the original behaviour
Memory: training rows are streamed to LightGBM through lgb.Sequence (cache is memory-mapped), peak about 3-4 GB.
"""
import os
import time

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from r5b_expo import exposure_feats, first_event_mask

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
MODE = os.environ.get("MODE", "val"); NT = int(os.environ.get("N_THREADS", 8)); CONTROL = int(os.environ.get("CONTROL", 1))
DAY, T0 = 86400, 1737331200; F32 = np.float32
BAG_CFGS = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=1500),
            dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, n=1200)]
TAG = os.environ.get("TAG", "tsx24")
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
r_ts = T["e_ts"][T["r_ev"]]
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
if MODE == "val":
    D, PRE = os.environ.get("VAL_DIR", "data/spec"), os.environ.get("VAL_PRE", "pt2tsn24_")
    Xtr = np.load(f"{D}/{PRE}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{D}/{PRE}ytr.npy"); Rtr = np.load(f"{D}/{PRE}Rtr.npy")
    Xte = np.load(f"{D}/{PRE}Xva.npy"); Rte = np.load(f"{D}/{PRE}Rva.npy"); yte = np.load(f"{D}/{PRE}yva.npy")
    cols = open(f"{D}/{PRE}cols.txt").read().split(); scale = 1.0; c_te = T0 + int(os.environ.get("VAL_DAY", 4)) * DAY
    te_u, te_i, te_ts = T["r_user"][Rte], T["r_item"][Rte], r_ts[Rte]
else:
    meta = open("data/final_meta.txt").read() if os.path.exists("data/final_meta.txt") else ""
    assert meta.startswith("K_SVD=24\n"), f"Q31 guard: data/final_* is not the K24 cache ({meta[:12]!r})"
    Xtr = np.load("data/final_Xtr.npy", mmap_mode="r"); ytr = np.load("data/final_ytr.npy"); Rtr = np.load("data/final_Rtr.npy")
    Xte = np.load("data/final_Xev.npy"); Rte = np.load("data/final_Rev.npy"); yte = None
    cols = open("data/final_cols.txt").read().split(); scale = 1.1; c_te = T0 + 7 * DAY
    te_u, te_i, te_ts = E["r_user"][Rte], E["r_item"][Rte], E["e_ts"][E["r_ev"][Rte]]
cb = cols.index("postU_pclick")
ets = r_ts[Rtr]
blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(starts):
    blk[s:] = b + 1
assert ((ets >= T0 + blk * DAY)).all(), "a training row lies before its block's cutoff"
say(f"{MODE}: train rows {len(Rtr):,}, blocks {[(int(d), int((blk == d).sum())) for d in np.unique(blk)]}")


def feats(c, u, i, ts):
    m = r_ts < c                                                    # leak check: base impressions strictly before c
    return exposure_feats(T["r_user"][m], T["r_item"][m], u, i, first_event_mask(u, ts))


Fte = feats(c_te, te_u, te_i, te_ts); names = sorted(Fte)
Ate = np.column_stack([Fte[k] for k in names]).astype(F32); del Fte
Ftr = np.zeros((len(Rtr), len(names)), F32)
for d in np.unique(blk):
    m = blk == d; rr = Rtr[m]
    Fd = feats(T0 + d * DAY, T["r_user"][rr], T["r_item"][rr], r_ts[rr])
    Ftr[m] = np.column_stack([Fd[k] for k in names]); del Fd
    say(f"  exposure features for cutoff day {d}")
init_tr = np.empty(len(Rtr))
for s in range(0, len(Rtr), 500000):
    init_tr[s:s + 500000] = logit(np.asarray(Xtr[s:s + 500000, cb], dtype=np.float64))


class Seq(lgb.Sequence):
    def __init__(self, X, F):
        self.X, self.F, self.batch_size = X, F, 200000

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            row = np.r_[self.X[idx], self.F[idx]] if self.F is not None else np.asarray(self.X[idx])
            return row.astype(np.float64)                         # LightGBM's bin sampler wants doubles
        a = np.asarray(self.X[idx], dtype=F32)
        return np.hstack([a, self.F[idx]]) if self.F is not None else a


def bag(with_expo):
    dtr = lgb.Dataset(Seq(Xtr, Ftr if with_expo else None), ytr, init_score=init_tr, free_raw_data=True,
                      params={"num_threads": NT, "verbose": -1})
    dtr.construct()
    XT = np.hstack([Xte, Ate]) if with_expo else Xte; init_te = logit(XT[:, cb].astype(np.float64))
    rk = np.zeros(len(XT))
    for cf in BAG_CFGS:
        cf = dict(cf); n = int(cf.pop("n") * scale)
        for seed in (1, 2):
            prm = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                       num_threads=NT, seed=seed, **cf)
            mdl = lgb.train(prm, dtr, n)
            z = mdl.predict(XT, raw_score=True) + init_te
            rk += rankdata(z)
            msg = f"  {'expo' if with_expo else 'ctrl'} model {cf} seed {seed}: {n} rounds"
            if yte is not None:
                msg += f", single AUC {roc_auc_score(yte, z):.5f}, bag so far {roc_auc_score(yte, rk):.5f}"
            say(msg)
            if with_expo and cf is not None and seed == 1 and cf["num_leaves"] == 31:
                imp = mdl.feature_importance("gain"); allc = cols + names; order = np.argsort(-imp)
                rank = {allc[j]: int(np.where(order == j)[0][0]) for j in range(len(cols), len(allc))}
                say("  exposure feature gain ranks:", sorted(rank.items(), key=lambda x: x[1])[:10])
    return rk / rk.max()


p = bag(True)
if MODE == "val":
    np.save(f"data/pt2{TAG}e_pva_bag.npy", p)
    for nm, src in (("Rva", Rte), ("yva", yte)):
        np.save(f"data/pt2{TAG}e_{nm}.npy", src)
    say(f"VAL expo bag AUC {roc_auc_score(yte, p):.5f}")
    if CONTROL:
        pc = bag(False); np.save(f"data/pt2{TAG}c_pva_bag.npy", pc)
        for nm, src in (("Rva", Rte), ("yva", yte)):
            np.save(f"data/pt2{TAG}c_{nm}.npy", src)
        say(f"VAL control bag AUC {roc_auc_score(yte, pc):.5f}")
        nE = len(yte) // 10; rng = np.random.default_rng(0)
        rows = [(rng.integers(0, nE, nE)[:, None] * 10 + np.arange(10)).ravel() for _ in range(200)]
        d = [roc_auc_score(yte[r], p[r]) - roc_auc_score(yte[r], pc[r]) for r in rows]
        say(f"expo vs control bag: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
else:
    os.makedirs("data/l1", exist_ok=True); np.save("data/l1/tsfx24e_ev.npy", p)
    say(f"wrote data/l1/tsfx24e_ev.npy ({len(p):,} rows, aligned with data/final_Rev.npy)")
