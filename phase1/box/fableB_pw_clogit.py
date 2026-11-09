#!/usr/bin/env python3
"""fable-B PW (pre-registered box/MESSAGES.md 13:10 UTC 4 Nov): box5_r95_clogit.py with ONLY the objective swapped: a CROSS-EVENT pairwise
logistic (global-AUC surrogate; PW_K = 4 random negatives per positive from ALL train negatives, re-drawn each round; not within-event),
score = sigmoid(raw) (rank-equivalent). Everything else = R95: rg frames (FR), rg_params base with lr 0.05 / 63 leaves / min_data 300 / l2 10,
MODE val (early stop on the val curve, pool-order file) / c6 (fixed rounds = the val n*, ROWS order) / final (n* x 1.42, eval order).
  MODE=val SEED=0 FR=../box5_dl/r84r/x OUT=box/work/fableB_pw python box/fableB_pw_clogit.py
--- original R95 header follows ---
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
MODE, FR, OUT, SEED = os.environ.get("MODE", "val"), os.environ["FR"], os.environ.get("OUT", "box/work/fableB_pw"), int(os.environ.get("SEED", 0))
os.makedirs(OUT, exist_ok=True); NAME = f"fableB_pw_s{SEED}"; SC = {"val": 1737676800, "c3": 1737590400, "c6": 1737849600}.get(MODE, 1737936000)   # c3 / c6: R170 / R171 origins (box5)
meta = ["rowid", "event", "user", "clicked"]


def load(f):
    p = pl.read_parquet(f).with_row_index("_o").sort(["event", "_o"]).drop("_o")
    cnt = p.group_by("event").len(); assert (cnt["len"] == 10).all(), f"{f}: events without exactly 10 rows"
    return p


trf = sorted(glob.glob(f"{FR}/*train_*_{SC}.parquet")); tef = glob.glob(f"{FR}/*score_{SC}_*.parquet"); assert len(trf) == (4 if MODE == "c3" else 6) and len(tef) == 1, (len(trf), len(tef))   # c6: 3 cuts C3-C5 x {day, first}
te = load(tef[0]); cols = [c for c in te.columns if c not in meta]
parts = [load(f) for f in trf]
X = np.vstack([p.select(cols).to_numpy().astype(np.float32) for p in parts]); y = np.concatenate([p["clicked"].to_numpy() for p in parts]).astype(np.float64)
del parts
xte = te.select(cols).to_numpy().astype(np.float32)
say(f"{MODE}: train {X.shape} ({len(X) // 10:,} events, click rate {y.mean():.4f}), test {xte.shape}")
F0 = float(os.environ.get("F0", 0.0))


def slate_p(f):
    return 1.0 / (1.0 + np.exp(-f))          # PW: a monotone map of the raw score (rank-equivalent); kept for the r95 plumbing


PW_K = int(os.environ.get("PW_K", 4)); pw_rng = np.random.default_rng(SEED); POS = np.flatnonzero(y == 1); NEG = np.flatnonzero(y == 0); HFLOOR = 1e-6
say(f"PW cross-event pairwise logistic: {len(POS):,} positives x K {PW_K} negatives (uniform over all {len(NEG):,} negatives, re-drawn each round)")


def fobj(preds, ds):
    """fable-B PW: pairwise logistic over sampled CROSS-EVENT (pos, neg) pairs = a global-AUC surrogate.
    l = log(1 + exp(s_neg - s_pos)); d l / d s_pos = -sig, d l / d s_neg = +sig, sig = sigmoid(s_neg - s_pos); hess sig (1 - sig)."""
    neg = pw_rng.choice(NEG, size=(len(POS), PW_K), replace=True)
    sig = 1.0 / (1.0 + np.exp(-(preds[neg] - preds[POS][:, None]))); h = sig * (1 - sig)
    g = np.zeros(len(preds)); hh = np.zeros(len(preds))
    g[POS] = -sig.sum(1); hh[POS] = h.sum(1)
    np.add.at(g, neg.ravel(), sig.ravel()); np.add.at(hh, neg.ravel(), h.ravel())
    return g / PW_K, np.maximum(hh / PW_K, HFLOOR)


P = json.load(open("box/rg_params.json")); P.pop("_rounds"); P.pop("_seed_keys", None); P.pop("objective")
P.update(objective=fobj, num_threads=int(os.environ.get("NT", 64)), seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED, verbose=-1,
         bagging_fraction=1.0, bagging_freq=0, learning_rate=float(os.environ.get("LR", 0.05)), num_leaves=int(os.environ.get("LEAVES", 63)),
         min_data_in_leaf=int(os.environ.get("MINDATA", 300)), lambda_l2=10.0, min_sum_hessian_in_leaf=1e-3, boost_from_average=False)
say(f"params {dict((k, v) for k, v in P.items() if k != 'objective')}, init {F0}")
dtr = lgb.Dataset(X, label=y, init_score=np.full(len(X), F0), free_raw_data=True)
FIXED_N = int(os.environ.get("FIXED_N", 250))   # oldboy / mia 12:59: NO val-label n* selection for a new member's gate column: fixed rounds (250 = R95's shipped C4 n*; final x1.42)
if MODE == "val" and FIXED_N > 0:
    yte = te["clicked"].to_numpy().astype(int); n = FIXED_N; bst = lgb.train(P, dtr, n); p = slate_p(bst.predict(xte, raw_score=True) + F0)
    say(f"VAL PW seed {SEED}: global AUC {roc_auc_score(yte, p):.5f} at FIXED n {n} (no val selection)")
    P_ = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = P_["va_rowidx"]
    rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"].to_numpy()
    pos = pl.DataFrame({"rowid": rid[vri].astype(str)}).join(te.select("rowid").with_row_index("i"), on="rowid", how="left")["i"].to_numpy()
    miss = np.isnan(pos.astype(float)); assert miss.mean() < 5e-4; pos = np.where(miss, 0, pos).astype(np.int64)
    assert np.array_equal(yte[pos][~miss], P_["y_va"].astype(int)[~miss]), "labels differ after the rowid map"
    q = p[pos].copy(); q[miss] = np.median(p); np.save(f"{OUT}/{NAME}_va.npy", q); np.save(f"{OUT}/{NAME}_Rva.npy", vri)
    json.dump({"nstar": n, "fixed": True, "auc": float(roc_auc_score(yte, p))}, open(f"{OUT}/{NAME}_nstar.json", "w"))
elif MODE == "val":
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
    nh = max(50, int(round(n / 2 / 50)) * 50); ph = slate_p(bst.predict(xte, num_iteration=nh, raw_score=True) + F0)
    say(f"VAL PW seed {SEED}: global AUC {roc_auc_score(yte, p):.5f} at n* {n}; at n*/2 ({nh}) {roc_auc_score(yte, ph):.5f}")
    P_ = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = P_["va_rowidx"]
    rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"].to_numpy()
    pos = pl.DataFrame({"rowid": rid[vri].astype(str)}).join(te.select("rowid").with_row_index("i"), on="rowid", how="left")["i"].to_numpy()
    miss = np.isnan(pos.astype(float)); assert miss.mean() < 5e-4; pos = np.where(miss, 0, pos).astype(np.int64)
    assert np.array_equal(yte[pos][~miss], P_["y_va"].astype(int)[~miss]), "labels differ after the rowid map"
    q = p[pos].copy(); q[miss] = np.median(p); np.save(f"{OUT}/{NAME}_va.npy", q); np.save(f"{OUT}/{NAME}_Rva.npy", vri)
    qh = ph[pos].copy(); qh[miss] = np.median(ph); np.save(f"{OUT}/{NAME}_half_va.npy", qh)
    json.dump({"nstar": n, "nhalf": nh, "auc": float(roc_auc_score(yte, p)), "auc_half": float(roc_auc_score(yte, ph))}, open(f"{OUT}/{NAME}_nstar.json", "w"))
elif MODE in ("c3", "c6"):   # R170: FIXED rounds = the shipped C4 n* of this seed (no selection on C3 labels); scored rows = box3_c3_rows order
    n = int(json.load(open(os.environ.get("NSTAR_JSON", f"{OUT}/{NAME}_nstar.json")))["nstar"]); bst = lgb.train(P, dtr, n)
    p = slate_p(bst.predict(xte, raw_score=True) + F0)
    import hashlib   # mia 11:53: defaults keyed on MODE, rows file md5 asserted
    DF = {"c3": ("../box5_dl/r170/box3_c3_rows.npy", "../box5_dl/r170/box3_c3_y.npy", "a75a00e6"),
          "c6": ("box/work/box5_r152/box5_d6_rows.npy", "box/work/box5_r152/box5_d6_y.npy", "dec258b6")}[MODE]
    RF = os.environ.get("ROWS", DF[0]); assert hashlib.md5(open(RF, "rb").read()).hexdigest()[:8] == DF[2], f"{RF} md5 != {DF[2]}"
    rows = np.load(RF).astype(np.int64); yc3 = np.load(os.environ.get("YF", DF[1])).astype(int)
    trid = np.load("box/work/box5_train_rowid.npy")
    pos = pl.DataFrame({"rowid": trid[rows].astype(str)}).join(te.select(pl.col("rowid").cast(pl.String)).with_row_index("i"), on="rowid", how="left")["i"]
    nmiss = pos.null_count(); assert nmiss <= 200, f"{nmiss} c3 rows missing from the score frame"   # box1 10:37: 110 tie-break rows absent
    miss = pos.is_null().to_numpy(); pos = pos.fill_null(0).to_numpy().astype(np.int64)
    assert np.array_equal(te["clicked"].to_numpy().astype(int)[pos][~miss], yc3[~miss]), "labels != box3_c3_y"
    q = p[pos].copy(); q[miss] = np.median(p); np.save(f"{OUT}/{NAME}_{MODE}_va.npy", q); say(f"{nmiss} {MODE} rows absent from the frame, median-filled")
    say(f"{MODE.upper()} PW seed {SEED}: {n} rounds (fixed = C4 n*), AUC {roc_auc_score(yc3, q):.5f}, rows {len(q):,} (ROWS order)")
else:
    n = int(round(json.load(open(f"{OUT}/{NAME}_nstar.json"))["nstar"] * 1.42)); bst = lgb.train(P, dtr, n)
    p = slate_p(bst.predict(xte, raw_score=True) + F0)
    E = np.load("data/eval.npz"); rid = E["r_rowid"].astype(str)
    pos = pl.DataFrame({"rowid": rid}).join(te.select("rowid").with_row_index("i"), on="rowid", how="left")["i"].to_numpy()
    miss = np.isnan(pos.astype(float)); assert miss.mean() < 5e-4, int(miss.sum()); pos = np.where(miss, 0, pos).astype(np.int64)
    q = p[pos].copy(); q[miss] = np.median(p); assert np.isfinite(q).all()
    np.save(f"{OUT}/{NAME}_ev.npy", q); np.save(f"{OUT}/{NAME}_Rev.npy", np.arange(len(rid))); say(f"FINAL PW seed {SEED}: {n} rounds, {int(miss.sum())} median-filled")
