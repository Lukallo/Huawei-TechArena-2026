#!/usr/bin/env python3
"""box1 R151 RESIDUAL rg member (Marsellus 02:19): the rg LightGBM (box/rg_params.json, 1200 rounds) on the model-ready r84v_ frames
(277 rgxg6 cols) with a FIXED init_score = K * z_R102(user, frame cutoff c), z_R102 = std probit of magpie's R102 per-user
beta-binomial has-click rate (prior a 5.85, b 3.44, no decay) over the user's events < c; each training frame uses its own cutoff,
the val frame uses C4. The member is scored WITHOUT the init (raw tree output) = what the offsets don't cover, written in pool order.
  K=0.6 SEED=0 python box/box1_r151_resid.py   (K in logit units per sd of z; K 0 = the plain rgxg6 recipe as control)
"""
import os, glob, json, numpy as np, pandas as pd, polars as pl, lightgbm as lgb
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score
K = float(os.environ.get("K", 0.6)); SEED = int(os.environ.get("SEED", 0)); FR = "box/work/r84/ready_val"; OUT = "box/work/r151"; os.makedirs(OUT, exist_ok=True)
T = np.load("data/train.npz"); ets, eu = T["e_ts"], T["e_user"].astype(np.int64); o = np.argsort(T["r_ev"], kind="stable"); hc = T["r_click"][o].reshape(-1, 10).max(1)
NU = int(eu.max()) + 1; A_, B_ = 5.85, 3.44
def zr102(c):
    m = ets < c; n = np.bincount(eu[m], minlength=NU).astype(float); k = np.bincount(eu[m], weights=hc[m].astype(float), minlength=NU)
    q = (A_ + k) / (A_ + B_ + n); z = ndtri(q); return (z - z.mean()) / z.std()
rid = pl.scan_csv("/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
pos = pl.DataFrame({"rowid": rid, "r": np.arange(len(rid))}); r_user = T["r_user"].astype(np.int64)
def frame(f):
    df = pl.read_parquet(f); cols = [c for c in df.columns if c not in ("rowid", "event", "user", "clicked")]
    c = int(os.path.basename(f).split("_")[1]); R = df.select("rowid").join(pos, on="rowid", how="left")["r"].to_numpy().astype(np.int64)
    init = K * zr102(c)[r_user[R]]
    return df.select(cols).to_numpy().astype(np.float32), df["clicked"].to_numpy(), init, df["rowid"]
Xs, ys, Is = [], [], []
for f in sorted(glob.glob(f"{FR}/train_*.parquet")):
    X, yy, ii, _ = frame(f); Xs.append(X); ys.append(yy); Is.append(ii)
X, y, I = np.concatenate(Xs), np.concatenate(ys), np.concatenate(Is); del Xs
Xv, yv, Iv, rv = frame(glob.glob(f"{FR}/score_*.parquet")[0])
P = json.load(open("box/rg_params.json")); R_ = P.pop("_rounds"); P.pop("_seed_keys"); P.update(seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED, num_threads=int(os.environ.get("NT", 12)))
m = lgb.train(P, lgb.Dataset(X, y, init_score=I), R_)
raw = m.predict(Xv, raw_score=True)
print(f"R151 K {K} seed {SEED}: frame AUC raw (residual) {roc_auc_score(yv, raw):.5f} | raw + init {roc_auc_score(yv, raw + Iv):.5f}", flush=True)
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); keys = pl.DataFrame({"rowid": rid.to_numpy()[Z["va_rowidx"]].astype(str)})
pp = keys.join(pl.DataFrame({"rowid": rv, "p": raw}), on="rowid", how="left")["p"].to_numpy().astype(float); pp = np.where(np.isnan(pp), np.nanmedian(pp), pp)
np.save(f"{OUT}/r151_K{K:g}_va_seed{SEED}.npy", pp)
