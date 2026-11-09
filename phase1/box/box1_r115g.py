#!/usr/bin/env python3
"""R115(g) box1: NESTED LOGIT variant of box5_r95_clogit.py (LAM env; LAM = 1 reproduces R95). Original doc:
R95 (box5): conditional-logit LightGBM with an outside option on box1's model-ready rg frames (r84v_ val / r84s_ final; 277 rgxg6 cols).
Rows grouped by event (10 contiguous rows per event, asserted); utilities f_j, outside option fixed at 0:
  p_j = exp(f_j) / (1 + sum_k exp(f_k)); grad p - y, hess p (1 - p)   (box1's R78 objective, here on the rg frames)
Params (Marsellus 21:31): rg_params.json base (ff 0.8) with bagging 1.0 (whole events), lr 0.05, 63 leaves, min_data 300, l2 10,\nmin_sum_hessian 1e-3, hess floor 1e-4, init 0 / boost_from_average off. Score = p (rank-equivalent to log p).
MODE=val: rounds up to NMAX, val global AUC of p every 50 rounds, early stop (patience 300) -> n* (house convention), pool-order val file.
MODE=final: n* x 1.42 (NSTAR from the val json), eval-order file.
  MODE=val SEED=0 FR=../box5_dl/r84r/x OUT=box/work/box5_r95 python box/box5_r95_clogit.py
"""
import glob
import json
import os
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE, FR, OUT, SEED = os.environ.get("MODE", "val"), os.environ["FR"], os.environ.get("OUT", "box/work/box5_r95"), int(os.environ.get("SEED", 0))
os.makedirs(OUT, exist_ok=True); NAME = os.environ.get("NAME", "box1_r115g") + f"_s{SEED}"; SC = 1737676800 if MODE == "val" else 1737936000
meta = ["rowid", "event", "user", "clicked"]


def load(f):
    p = pl.read_parquet(f).with_row_index("_o").sort(["event", "_o"]).drop("_o")
    cnt = p.group_by("event").len(); assert (cnt["len"] == 10).all(), f"{f}: events without exactly 10 rows"
    return p


trf = sorted(glob.glob(f"{FR}/*train_*_{SC}.parquet")); tef = glob.glob(f"{FR}/*score_{SC}_*.parquet"); assert len(trf) >= 1 and len(tef) == 1
te = load(tef[0]); cols = [c for c in te.columns if c not in meta]
parts = [load(f) for f in trf]
X = np.vstack([p.select(cols).to_numpy().astype(np.float32) for p in parts]); y = np.concatenate([p["clicked"].to_numpy() for p in parts]).astype(np.float64)
del parts
xte = te.select(cols).to_numpy().astype(np.float32)
say(f"{MODE}: train {X.shape} ({len(X) // 10:,} events, click rate {y.mean():.4f}), test {xte.shape}")
F0 = float(os.environ.get("F0", 0.0))


LAM = float(os.environ.get("LAM", 0.7))   # R115(g) nested logit: nest = the 10 candidates, outside alone; LAM = 1 -> R95


def _parts(f):
    z = f.reshape(-1, 10) / LAM; m = z.max(1, keepdims=True); e = np.exp(z - m); se = e.sum(1, keepdims=True)
    s = e / se                                                   # within-slate shares softmax(f / LAM)
    iv = LAM * (m + np.log(se))                                  # LAM * inclusive value = LAM * log sum exp(f / LAM)
    pn = 1.0 / (1.0 + np.exp(-iv))                               # P(choose the inside nest) vs the outside option (utility 0)
    return s, pn


def slate_p(f):
    s, pn = _parts(f); return (pn * s).ravel()


def fobj(preds, ds):
    s, pn = _parts(preds); Y = y.reshape(-1, 10); clk = Y.sum(1, keepdims=True) > 0
    # d logL / d f_j: clicked event: (1 - Pn) s_j + (y_j - s_j) / LAM;  no-click event: -Pn s_j
    gl = np.where(clk, (1 - pn) * s + (Y - s) / LAM, -pn * s)
    h = pn * (1 - pn) * s * s + np.where(clk, s * (1 - s) / LAM ** 2, 0.0)
    return (-gl).ravel(), np.maximum(h, 1e-4).ravel()


P = json.load(open("box/rg_params.json")); P.pop("_rounds"); P.pop("_seed_keys", None); P.pop("objective")
P.update(objective=fobj, num_threads=int(os.environ.get("NT", 64)), seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED, verbose=-1,
         bagging_fraction=1.0, bagging_freq=0, learning_rate=float(os.environ.get("LR", 0.05)), num_leaves=int(os.environ.get("LEAVES", 63)),
         min_data_in_leaf=int(os.environ.get("MINDATA", 300)), lambda_l2=10.0, min_sum_hessian_in_leaf=1e-3, boost_from_average=False)
say(f"params {dict((k, v) for k, v in P.items() if k != 'objective')}, init {F0}")
dtr = lgb.Dataset(X, label=y, init_score=np.full(len(X), F0), free_raw_data=True)
if MODE == "val":
    yte = te["clicked"].to_numpy().astype(int); dte = lgb.Dataset(xte, label=yte, init_score=np.full(len(xte), F0), reference=dtr)
    it = [0]

    def feval(preds, ds):
        it[0] += 1
        if it[0] % 50:
            return "gauc", 0.0, True
        return "gauc", roc_auc_score(yte, slate_p(preds)), True
    hist = {}
    bst = lgb.train(P, dtr, int(os.environ.get("NMAX", 4000)), valid_sets=[dte], feval=feval,
                    callbacks=[lgb.record_evaluation(hist)])
    curve = np.array(hist["valid_0"]["gauc"]); idx = np.arange(49, len(curve), 50); n = int(idx[np.argmax(curve[idx])] + 1)
    say("val curve " + " ".join(f"{i + 1}:{curve[i]:.5f}" for i in idx[::4]))
    p = slate_p(bst.predict(xte, num_iteration=n, raw_score=True) + F0)
    say(f"VAL R95 seed {SEED}: global AUC {roc_auc_score(yte, p):.5f} at n* {n}")
    P_ = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = P_["va_rowidx"]
    rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"].to_numpy()
    pos = pl.DataFrame({"rowid": rid[vri].astype(str)}).join(te.select("rowid").with_row_index("i"), on="rowid", how="left")["i"].to_numpy()
    miss = np.isnan(pos.astype(float)); assert miss.mean() < 5e-4; pos = np.where(miss, 0, pos).astype(np.int64)
    assert np.array_equal(yte[pos][~miss], P_["y_va"].astype(int)[~miss]), "labels differ after the rowid map"
    q = p[pos].copy(); q[miss] = np.median(p); np.save(f"{OUT}/{NAME}_va.npy", q); np.save(f"{OUT}/{NAME}_Rva.npy", vri)
    json.dump({"nstar": n, "auc": float(roc_auc_score(yte, p))}, open(f"{OUT}/{NAME}_nstar.json", "w"))
else:
    n = int(round(json.load(open(f"{OUT}/{NAME}_nstar.json"))["nstar"] * 1.42)); bst = lgb.train(P, dtr, n)
    p = slate_p(bst.predict(xte, raw_score=True) + F0)
    E = np.load("data/eval.npz"); rid = E["r_rowid"].astype(str)
    pos = pl.DataFrame({"rowid": rid}).join(te.select("rowid").with_row_index("i"), on="rowid", how="left")["i"].to_numpy()
    miss = np.isnan(pos.astype(float)); assert miss.mean() < 5e-4, int(miss.sum()); pos = np.where(miss, 0, pos).astype(np.int64)
    q = p[pos].copy(); q[miss] = np.median(p); assert np.isfinite(q).all()
    np.save(f"{OUT}/{NAME}_ev.npy", q); np.save(f"{OUT}/{NAME}_Rev.npy", np.arange(len(rid))); say(f"FINAL R95 seed {SEED}: {n} rounds, {int(miss.sum())} median-filled")
