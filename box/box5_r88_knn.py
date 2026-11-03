#!/usr/bin/env python3
"""R88 (box5): kNN / prototype learner on box1's model-ready rg frames (r84v_* val / r84s_* final; rowid, event, user, clicked + 277 cols).
Preprocess fitted on a 1M-row random sample of the stacked TRAIN frames only: NaN -> column median, per-column rank-gauss
(QuantileTransformer, normal), then PCA to 32 dims (standardised components). Reference set = that 1M sample with its labels.
Score = click rate of the K nearest reference rows (exact Euclidean kNN, torch matmul + topk on CPU), for K in KS; also a
distance-weighted variant (w = 1 / (d + eps)). Test rows = the score frame. Output in pool val order (MODE=val; rowid map via train.csv,
70 missing pool rows median-filled) or eval order (MODE=final; rowid map via data/eval.npz r_rowid).
  MODE=val D=../box5_dl/r84r/x OUT=box/work/box5_r88 python box/box5_r88_knn.py
"""
import glob
import os
import time

import numpy as np
import polars as pl
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE, D, OUT = os.environ.get("MODE", "val"), os.environ["D"], os.environ.get("OUT", "box/work/box5_r88"); os.makedirs(OUT, exist_ok=True)
NREF, DIM, SEED = int(os.environ.get("NREF", 1_000_000)), int(os.environ.get("DIM", 32)), int(os.environ.get("SEED", 0))
KS = [int(k) for k in os.environ.get("KS", "50,200,800").split(",")]; torch.set_num_threads(int(os.environ.get("NT", 64)))
score = 1737676800 if MODE == "val" else 1737936000
trf = sorted(glob.glob(f"{D}/train_*_{score}.parquet")); tef = glob.glob(f"{D}/score_{score}_*.parquet")
assert len(trf) == 6 and len(tef) == 1, (trf, tef)
meta = ["rowid", "event", "user", "clicked"]
te = pl.read_parquet(tef[0]); cols = [c for c in te.columns if c not in meta]
n = [pl.scan_parquet(f).select(pl.len()).collect().item() for f in trf]; N = sum(n)
rng = np.random.default_rng(SEED); pick = np.sort(rng.choice(N, min(NREF, N), replace=False))
X = np.empty((len(pick), len(cols)), np.float32); y = np.empty(len(pick), np.float32); at = 0; off = 0
for f, k in zip(trf, n):
    sel = pick[(pick >= off) & (pick < off + k)] - off
    p = pl.read_parquet(f); assert [c for c in p.columns if c not in meta] == cols, f
    X[at:at + len(sel)] = p.select(cols).to_numpy().astype(np.float32)[sel]; y[at:at + len(sel)] = p["clicked"].to_numpy()[sel]
    at += len(sel); off += k; del p
assert at == len(pick)
xte = te.select(cols).to_numpy().astype(np.float32)
say(f"{MODE}: reference {X.shape} sampled from {N:,} train rows ({y.mean():.4f} click rate), test {xte.shape}")
for A in (X, xte):
    A[~np.isfinite(A)] = np.nan
med = np.nanmedian(X, 0); med[np.isnan(med)] = 0
for A in (X, xte):
    r, c = np.where(np.isnan(A)); A[r, c] = med[c]
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=SEED).fit(X)
Xq = qt.transform(X).astype(np.float32); Tq = qt.transform(xte).astype(np.float32)
pca = PCA(DIM, random_state=SEED).fit(Xq[rng.choice(len(Xq), 300_000, replace=False)])
Z = pca.transform(Xq).astype(np.float32); ZT = pca.transform(Tq).astype(np.float32)
sd = Z.std(0); Z /= sd; ZT /= sd
say(f"PCA {DIM}: explained {pca.explained_variance_ratio_.sum():.3f}")
R = torch.from_numpy(Z); Rn = (R * R).sum(1); Y = torch.from_numpy(y); KM = max(KS)
outs = {k: np.empty(len(ZT), np.float32) for k in KS}; outw = {k: np.empty(len(ZT), np.float32) for k in KS}
B = 2048
with torch.no_grad():
    for s in range(0, len(ZT), B):
        q = torch.from_numpy(ZT[s:s + B]); d2 = (q * q).sum(1, keepdim=True) - 2 * q @ R.T + Rn[None, :]
        dv, ix = torch.topk(d2, KM, dim=1, largest=False); lab = Y[ix]; w = 1.0 / (dv.clamp_min(0).sqrt() + 1e-3)
        for k in KS:
            outs[k][s:s + B] = lab[:, :k].mean(1).numpy(); outw[k][s:s + B] = ((lab[:, :k] * w[:, :k]).sum(1) / w[:, :k].sum(1)).numpy()
        if s % (B * 40) == 0:
            say(f"  {s:,} / {len(ZT):,}")
res = {**{f"k{k}": outs[k] for k in KS}, **{f"k{k}w": outw[k] for k in KS}}
if MODE == "val":
    from sklearn.metrics import roc_auc_score
    yte = te["clicked"].to_numpy().astype(int); say("frame AUC " + ", ".join(f"{a} {roc_auc_score(yte, v):.5f}" for a, v in res.items()))
    P = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = P["va_rowidx"]
    rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"].to_numpy()
    pos = pl.DataFrame({"rowid": rid[vri].astype(str)}).join(te.select("rowid").with_row_index("i"), on="rowid", how="left")["i"].to_numpy()
    miss = np.isnan(pos.astype(float)); assert miss.mean() < 5e-4; pos = np.where(miss, 0, pos).astype(np.int64)
    assert np.array_equal(yte[pos][~miss], P["y_va"].astype(int)[~miss]), "labels differ after the rowid map"
    for a, v in res.items():
        q = v[pos].copy(); q[miss] = np.median(v); np.save(f"{OUT}/box5_r88{a}_va.npy", q); np.save(f"{OUT}/box5_r88{a}_Rva.npy", vri)
    say(f"wrote {OUT}/box5_r88<arm>_{{va,Rva}}.npy in pool val order ({int(miss.sum())} median-filled)")
else:
    E = np.load("data/eval.npz"); rid = E["r_rowid"].astype(str)
    pos = pl.DataFrame({"rowid": rid}).join(te.select("rowid").with_row_index("i"), on="rowid", how="left")["i"].to_numpy()
    miss = np.isnan(pos.astype(float)); assert miss.mean() < 5e-4, int(miss.sum()); pos = np.where(miss, 0, pos).astype(np.int64)
    for a in os.environ.get("ARMS", ",".join(res)).split(","):
        q = res[a][pos].copy(); q[miss] = np.median(res[a]); assert np.isfinite(q).all()
        np.save(f"{OUT}/box5_r88{a}_ev.npy", q); np.save(f"{OUT}/box5_r88{a}_Rev.npy", np.arange(len(rid)))
    say(f"wrote eval-order files ({int(miss.sum())} median-filled)")
