#!/usr/bin/env python3
"""box4 R115 (c) HURDLE PAIR on the rg frames (Marsellus 23:33): an outside-option model in two parts, used as a split offset.
  event part   LightGBM binary P(any click in the event) on EVENT aggregates of the 277 rg features (mean / max / min / std over the
               10 rows), trained on the training frames' events (early stop on 10 % held-out train events, x1.1 refit)
  within part  LightGBM rank_xendcg (listwise softmax cross-entropy over the 10 rows) on CLICKED training events only (same early stop)
  offset cols  m = std(probit(P_any)) broadcast to the event's rows; d = log share within the slate (score - logsumexp over the event),
               demeaned per event and scaled to unit sd
Frames: box1's model-ready r84v_* (val) / r84s_* (final), 277 feature cols + rowid / event / clicked; events of exactly 10 rows.
MODE=val: outputs in POOL va_rowidx order (rowid join through train.csv, as osprey_r84) -> OUT/box4_r115_{m,d}_va.npy;
MODE=final: eval rows in frame order + rowids -> OUT/box4_r115_{m,d}_ev.npy + box4_r115_ev_rowid.npy.
  MODE=val FRAMES=box/work/r84v PFX=r84v_ OUT=box/work/box4_r115 NT=90 python box/box4_r115_hurdle.py
"""
import glob
import os
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
MODE = os.environ.get("MODE", "val"); F = os.environ.get("FRAMES", "box/work/r84v"); PFX = os.environ.get("PFX", "r84v_")
OUT = os.environ.get("OUT", "box/work/box4_r115"); os.makedirs(OUT, exist_ok=True); NT = int(os.environ.get("NT", 90))
CUT = 1737676800 if MODE == "val" else 1737936000
SCORE = f"{F}/{PFX}score_{CUT}_{'val' if MODE == 'val' else 'eval'}_0.parquet"
TRS = sorted(glob.glob(f"{F}/{PFX}train_*_{CUT}.parquet")); assert TRS and os.path.exists(SCORE), (TRS, SCORE)
DROP = {"rowid", "event", "user", "clicked", "label", "y", "target"}


def load(p, cols=None):
    d = pl.read_parquet(p); c = d.group_by("event").len()
    d = d.filter(pl.col("event").is_in(c.filter(pl.col("len") == 10)["event"])).sort("event", "rowid")
    if cols is None:
        cols = [k for k, t in d.schema.items() if k not in DROP and t.is_numeric()]
    X = d.select([pl.col(k).cast(pl.Float32) for k in cols]).to_numpy(); X[~np.isfinite(X)] = np.nan
    return d["rowid"].cast(pl.String).to_numpy(), d["clicked"].fill_null(0).to_numpy().astype(np.int8), X, cols


def agg(X):  # (n_events*10, f) -> (n_events, 4f): mean / max / min / std over the slate (NaN-aware)
    X3 = X.reshape(-1, 10, X.shape[1])
    with np.errstate(all="ignore"):
        return np.hstack([np.nanmean(X3, 1), np.nanmax(X3, 1), np.nanmin(X3, 1), np.nanstd(X3, 1)]).astype(np.float32)


parts = [load(TRS[0])]; cols = parts[0][3]; parts += [load(p, cols) for p in TRS[1:]]
Xtr = np.concatenate([p[2] for p in parts]); ytr = np.concatenate([p[1] for p in parts]); del parts
rs, ys, Xs, _ = load(SCORE, cols)
ne = len(ytr) // 10; Yev = ytr.reshape(-1, 10); anytr = Yev.any(1).astype(np.int8)
say(f"{MODE}: train {ne:,} events ({len(TRS)} frames), {len(cols)} cols, has-click {anytr.mean():.4f}; score {len(rs) // 10:,} events")
rng = np.random.default_rng(0); ho = np.zeros(ne, bool); ho[rng.choice(ne, ne // 10, replace=False)] = True
# ---- event part
A = agg(Xtr); As = agg(Xs)
PE = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, bagging_fraction=0.8,
          bagging_freq=1, lambda_l2=10.0, num_threads=NT, verbose=-1, seed=0)
me = lgb.train({**PE, "metric": "auc"}, lgb.Dataset(A[~ho], anytr[~ho]), 3000, valid_sets=[lgb.Dataset(A[ho], anytr[ho])],
               callbacks=[lgb.early_stopping(100, verbose=False)])
nE = int(me.best_iteration * 1.1); say(f"event model: held-out n* {me.best_iteration} (AUC {me.best_score['valid_0']['auc']:.5f}) -> refit {nE}")
me = lgb.train(PE, lgb.Dataset(A, anytr), nE); pany = me.predict(As)
if MODE == "val":
    say(f"event part: score-frame event has-click AUC {roc_auc_score(ys.reshape(-1, 10).any(1), pany):.5f}")
# ---- within part (clicked events only, listwise softmax CE)
cl = np.flatnonzero(Yev.any(1)); rows = (cl[:, None] * 10 + np.arange(10)).ravel(); hoc = ho[cl]
rws = lambda ev: (ev[:, None] * 10 + np.arange(10)).ravel()
PW = dict(objective="rank_xendcg", learning_rate=0.05, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=0.8,
          bagging_freq=1, lambda_l2=10.0, num_threads=NT, verbose=-1, seed=0, metric="ndcg", eval_at=[10])
dtr = lgb.Dataset(Xtr[rws(cl[~hoc])], ytr[rws(cl[~hoc])], group=np.full((~hoc).sum(), 10))
dho = lgb.Dataset(Xtr[rws(cl[hoc])], ytr[rws(cl[hoc])], group=np.full(hoc.sum(), 10))
mw = lgb.train(PW, dtr, 3000, valid_sets=[dho], callbacks=[lgb.early_stopping(100, verbose=False)])
nW = int(mw.best_iteration * 1.1); say(f"within model: held-out n* {mw.best_iteration} (ndcg@10 {mw.best_score['valid_0']['ndcg@10']:.5f}) -> refit {nW}")
mw = lgb.train(PW, lgb.Dataset(Xtr[rows], ytr[rows], group=np.full(len(cl), 10)), nW); sw = mw.predict(Xs).reshape(-1, 10)
# ---- offset columns
q = norm.ppf(rankdata(pany) / (len(pany) + 1)); mcol = np.repeat((q - q.mean()) / q.std(), 10)
ls = sw - np.log(np.exp(sw - sw.max(1, keepdims=True)).sum(1, keepdims=True)) - sw.max(1, keepdims=True)
dd = (ls - ls.mean(1, keepdims=True)).ravel(); dcol = dd / dd.std()
assert np.isfinite(mcol).all() and np.isfinite(dcol).all()
if MODE == "val":
    from sklearn.metrics import roc_auc_score as auc
    ysv = ys.astype(int); clk = ys.reshape(-1, 10).any(1)
    wa = np.mean([auc(ys.reshape(-1, 10)[e], sw[e]) for e in np.flatnonzero(clk & (ys.reshape(-1, 10).sum(1) < 10))])
    say(f"within part: mean within-slate AUC on clicked score events {wa:.4f}")
    P = np.load("adx/pool_rg/pool_r6_rg.npz")
    rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy()
    keys = rid[P["va_rowidx"]].astype(str)
    for nm, col in (("m", mcol), ("d", dcol)):
        pp = pl.DataFrame({"rowid": keys}).join(pl.DataFrame({"rowid": rs, "v": col.astype(float)}), on="rowid", how="left",
                                                maintain_order="left")["v"].to_numpy().astype(float)
        miss = np.isnan(pp).mean(); assert miss < 1e-3, miss; pp[np.isnan(pp)] = 0.0
        np.save(f"{OUT}/box4_r115_{nm}_va.npy", pp.astype(np.float32))
    np.save(f"{OUT}/box4_r115_Rva.npy", P["va_rowidx"]); say(f"saved m / d (pool order; missing {miss:.1e} -> 0)")
else:
    np.save(f"{OUT}/box4_r115_m_ev.npy", mcol.astype(np.float32)); np.save(f"{OUT}/box4_r115_d_ev.npy", dcol.astype(np.float32))
    np.save(f"{OUT}/box4_r115_ev_rowid.npy", rs.astype(str)); say("saved ev m / d + rowids")
print("R115_DONE")
