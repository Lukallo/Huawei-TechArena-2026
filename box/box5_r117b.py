#!/usr/bin/env python3
"""R117b (magpie 00:00 'offset-aware R95', arm 1 = R102-only init; box5): box/box5_r95_clogit.py's 11-way softmax LightGBM on the r84v_ / r84s_
rg frames, but boosted FROM P4's R102 offset so the trees learn only what R102 misses.
R102 per frame row = tools/loop/mg_r102_bb.py MODE=rows at that frame's cutoff (train rows; rowid -> train row via train.csv order, cached
box/work/box5_train_rowid.npy), the val column constants REF_MU / REF_SD (standardised as P4's R102 term); eval score rows = MODE=final.
Init scale: P4 adds 0.02 x R102 on the BLEND's probit scale, which is not the clogit utility scale (R95 utilities sd ~1.4), so the init is
alpha + beta x z_R102 with (alpha, beta) fitted by the same 11-way softmax likelihood on the training rows (2 parameters, outside fixed 0).
Outputs per seed (OUT/box5_r117b_s<seed>_{va|ev}.npy, pool va_rowidx / eval.npz order): the RESIDUAL raw utility of the trees alone
(f_res = tree raw score, init excluded) = the candidate offset, plus the full p with init for reference (_full).
  MODE=val SEED=0 FR=../box5_dl/r84r/x OUT=box/work/box5_r117b python box/box5_r117b.py
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE, FR, OUT, SEED = os.environ.get("MODE", "val"), os.environ["FR"], os.environ.get("OUT", "box/work/box5_r117b"), int(os.environ.get("SEED", 0))
os.makedirs(OUT, exist_ok=True); SC = 1737676800 if MODE == "val" else 1737936000; NAME = f"box5_r117b_s{SEED}"
REF_MU, REF_SD = "0.340814", "0.238863"
meta = ["rowid", "event", "user", "clicked"]
trid = np.load("box/work/box5_train_rowid.npy"); rpos = pl.DataFrame({"rowid": trid, "tr": np.arange(len(trid))})


def r102_rows(rows, cut):
    with tempfile.TemporaryDirectory() as d:
        np.save(f"{d}/rows.npy", rows)
        env = {**os.environ, "MODE": "rows", "ROWS": f"{d}/rows.npy", "CUT": str(cut), "REF_MU": REF_MU, "REF_SD": REF_SD, "OUT": f"{d}/c.npy"}
        subprocess.run([sys.executable, "tools/loop/mg_r102_bb.py"], env=env, check=True, capture_output=True)
        return np.load(f"{d}/c.npy").astype(np.float64)


def load(f, score):
    p = pl.read_parquet(f).with_row_index("_o").sort(["event", "_o"]).drop("_o")
    assert (p.group_by("event").len()["len"] == 10).all(), f
    import re; base = os.path.basename(f); cut = int(re.search(r"train_(\d+)_", base).group(1)) if "train_" in base else SC
    if score and MODE == "final":
        E = np.load("data/eval.npz"); ep = pl.DataFrame({"rowid": E["r_rowid"].astype(str), "er": np.arange(len(E["r_rowid"]))})
        er = p.select("rowid").join(ep, on="rowid", how="left")["er"].to_numpy(); assert not np.isnan(er.astype(float)).any()
        z = np.load("../box5_dl/c13s/box3_r102_ev.npy").astype(np.float64).ravel()[er.astype(np.int64)]
    else:
        tr = p.select("rowid").join(rpos, on="rowid", how="left")["tr"].to_numpy(); assert not np.isnan(tr.astype(float)).any(), f"{f}: rowids"
        z = r102_rows(tr.astype(np.int64), cut)
    return p, z


trf = sorted(glob.glob(f"{FR}/*train_*_{SC}.parquet")); tef = glob.glob(f"{FR}/*score_{SC}_*.parquet"); assert len(trf) == 6 and len(tef) == 1
te, zte = load(tef[0], True); cols = [c for c in te.columns if c not in meta]
parts = [load(f, False) for f in trf]
X = np.vstack([p.select(cols).to_numpy().astype(np.float32) for p, _ in parts]); y = np.concatenate([p["clicked"].to_numpy() for p, _ in parts]).astype(np.float64)
z = np.concatenate([zz for _, zz in parts]); del parts
xte = te.select(cols).to_numpy().astype(np.float32)
say(f"{MODE}: train {X.shape}, test {xte.shape}; R102 z train mean {z.mean():.3f} sd {z.std():.3f}, test mean {zte.mean():.3f} sd {zte.std():.3f}")


def slate_p(f):
    zz = f.reshape(-1, 10); m = np.maximum(zz.max(1, keepdims=True), 0.0); e = np.exp(zz - m)
    return (e / (np.exp(-m) + e.sum(1, keepdims=True))).ravel()


def nll(th):
    p = slate_p(th[0] + th[1] * z); Y = y.reshape(-1, 10); P_ = p.reshape(-1, 10)
    return -(np.log(np.clip((P_ * Y).sum(1), 1e-12, None)) * (Y.sum(1) > 0) + np.log(np.clip(1 - P_.sum(1), 1e-12, None)) * (Y.sum(1) == 0)).mean()


ab = json.load(open(f"{OUT}/init_ab.json")) if MODE == "final" else None
if ab is None:
    r = minimize(nll, [-2.5, 0.1], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7}); ab = {"alpha": float(r.x[0]), "beta": float(r.x[1])}
    json.dump(ab, open(f"{OUT}/init_ab.json", "w"))
say(f"init = {ab['alpha']:.4f} + {ab['beta']:.4f} x z_R102")
init_tr = ab["alpha"] + ab["beta"] * z; init_te = ab["alpha"] + ab["beta"] * zte


def fobj(preds, ds):
    p = slate_p(preds); return p - y, np.maximum(p * (1 - p), 1e-4)


P = json.load(open("box/rg_params.json")); P.pop("_rounds"); P.pop("_seed_keys", None); P.pop("objective")
P.update(objective=fobj, num_threads=int(os.environ.get("NT", 32)), seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED, verbose=-1,
         bagging_fraction=1.0, bagging_freq=0, learning_rate=0.05, num_leaves=63, min_data_in_leaf=300, lambda_l2=10.0, min_sum_hessian_in_leaf=1e-3,
         boost_from_average=False)
dtr = lgb.Dataset(X, label=y, init_score=init_tr, free_raw_data=True)


def raw_of(p, ev_ids):
    _, g = np.unique(ev_ids, return_inverse=True); s = np.bincount(g, weights=p)
    return np.log(np.clip(p, 1e-12, None)) - np.log(np.clip(1 - s[g], 1e-9, None))


if MODE == "val":
    yte = te["clicked"].to_numpy().astype(int); hist = {}; it = [0]

    def feval(preds, ds):
        it[0] += 1
        return ("gauc", roc_auc_score(yte, slate_p(preds)), True) if it[0] % 50 == 0 else ("gauc", 0.0, True)
    dte = lgb.Dataset(xte, label=yte, init_score=init_te, reference=dtr)
    bst = lgb.train(P, dtr, int(os.environ.get("NMAX", 600)), valid_sets=[dte], feval=feval, callbacks=[lgb.record_evaluation(hist)])
    cv = np.array(hist["valid_0"]["gauc"]); idx = np.arange(49, len(cv), 50); n = int(idx[np.argmax(cv[idx])] + 1)
    say("val curve " + " ".join(f"{i + 1}:{cv[i]:.5f}" for i in idx))
    tree = bst.predict(xte, num_iteration=n, raw_score=True); pf = slate_p(tree + init_te); pr = slate_p(tree)
    say(f"VAL R117b seed {SEED}: n* {n}; AUC with init {roc_auc_score(yte, pf):.5f}, trees-only {roc_auc_score(yte, pr):.5f}, init-only {roc_auc_score(yte, slate_p(init_te)):.5f}")
    json.dump({"nstar": n}, open(f"{OUT}/{NAME}_nstar.json", "w"))
    Pz = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Pz["va_rowidx"]
    pos = pl.DataFrame({"rowid": trid[vri]}).join(te.select("rowid").with_row_index("i"), on="rowid", how="left")["i"].to_numpy()
    miss = np.isnan(pos.astype(float)); assert miss.mean() < 5e-4; pos = np.where(miss, 0, pos).astype(np.int64)
    assert np.array_equal(yte[pos][~miss], Pz["y_va"].astype(int)[~miss])
    T = np.load("data/train.npz"); evp = T["r_ev"][vri]
    for tag, pp in (("", pr), ("_full", pf)):
        q = pp[pos].copy(); q[miss] = np.median(pp); f = raw_of(q, evp); f[miss] = np.median(f[~miss]); np.save(f"{OUT}/{NAME}{tag}_va.npy", f.astype(np.float32))
    say(f"wrote {OUT}/{NAME}_va.npy (trees-only raw utility) + _full_va (with init), pool val order, {int(miss.sum())} filled")
else:
    n = int(round(json.load(open(f"{OUT}/{NAME}_nstar.json"))["nstar"] * 1.42)); bst = lgb.train(P, dtr, n)
    tree = bst.predict(xte, raw_score=True); E = np.load("data/eval.npz")
    er = te.select("rowid").join(pl.DataFrame({"rowid": E["r_rowid"].astype(str), "er": np.arange(len(E["r_rowid"]))}), on="rowid", how="left")["er"].to_numpy().astype(np.int64)
    for tag, pp in (("", slate_p(tree)), ("_full", slate_p(tree + init_te))):
        q = np.empty(len(E["r_rowid"])); q[er] = pp; f = raw_of(q, E["r_ev"]); assert np.isfinite(f).all(); np.save(f"{OUT}/{NAME}{tag}_ev.npy", f.astype(np.float32))
    say(f"FINAL R117b seed {SEED}: {n} rounds, eval order")
