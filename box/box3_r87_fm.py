#!/usr/bin/env python3
"""R87 (box3): additive logistic / factorisation machine on the rg model-ready frames (box1's r84v_* val / r84s_* final parquet:
rowid, event, user, clicked + 277 float32 feature_cols in r7_rg_lgbx order). A very different inductive bias from trees and nets.

Encoding: every column quantile-binned on a 500k-row sample of the TRAINING frames (31 interior edges = up to 32 bins, deduped
for discrete columns) + 1 NaN bin, one-hot. MODEL=lr: logit = b + sum_j w[bin_j] (pure additive, L2). MODEL=fm: + 0.5 * sum_k
((sum_j v_jk)^2 - sum_j v_jk^2) with k = K factors (Rendle FM). Adam, binary log loss, fixed EPOCHS, the LAST epoch is scored
(no selection on val; per-epoch val AUC is only logged). Only events with exactly 10 rows are used (as box/osprey_r84.py).
  MODEL=lr SEED=0 python box/box3_r87_fm.py val     -> box/work/r87/r87<model>_va_seed<s>.npy in POOL va_rowidx order (Rva = va_rowidx)
  MODEL=fm SEED=0 python box/box3_r87_fm.py final   -> box/work/r87/r87<model>_ev_seed<s>.npy in eval-frame rowid order + _ev_rowid.npy
"""
import glob
import os
import sys
import time

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score

t0 = time.time()
def log(*a): print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = sys.argv[1]; assert MODE in ("val", "final")
MODEL = os.environ.get("MODEL", "lr"); SEED = int(os.environ.get("SEED", 0)); K = int(os.environ.get("K", 16))
EPOCHS = int(os.environ.get("EPOCHS", 3)); LR = float(os.environ.get("LR", 2e-3)); WD = float(os.environ.get("WD", 1e-6))
BS = int(os.environ.get("BS", 8192)); NB = 32
FR = os.environ.get("FRAMES", "box/work/r87/frames"); OUT = "box/work/r87"; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(int(os.environ.get("NT", 44)))
pre, score = ("r84v_", "r84v_score_*_val_0.parquet") if MODE == "val" else ("r84s_", "r84s_score_*_eval_0.parquet")
META = {"rowid", "event", "user", "clicked"}


def load(p):
    d = pl.read_parquet(p)
    cnt = d.group_by("event").len(); d = d.filter(pl.col("event").is_in(cnt.filter(pl.col("len") == 10)["event"])).sort("event", "rowid")
    cols = [c for c in d.columns if c not in META]
    return d["rowid"].to_numpy(), d["clicked"].fill_null(0).to_numpy().astype(np.float32), d.select(cols).to_numpy().astype(np.float32), cols


trs = sorted(glob.glob(f"{FR}/{pre}train_*.parquet")); scs = sorted(glob.glob(f"{FR}/{score}")); assert trs and len(scs) == 1, (trs, scs)
parts = [load(p) for p in trs]; cols = parts[0][3]; assert all(p[3] == cols for p in parts)
ytr = np.concatenate([p[1] for p in parts]); Xtr = np.concatenate([p[2] for p in parts]); del parts
rte, yte, Xte, c2 = load(scs[0]); assert c2 == cols
log(f"{MODE}: {len(trs)} train frames {Xtr.shape}, score {Xte.shape}, {len(cols)} cols, train ctr {ytr.mean():.4f}")
# quantile bins from a training sample
rs = np.random.default_rng(0).choice(len(Xtr), min(500_000, len(Xtr)), replace=False); S = Xtr[rs]
edges, nb = [], []
for j in range(len(cols)):
    v = S[:, j]; v = v[np.isfinite(v)]
    e = np.unique(np.quantile(v, np.arange(1, NB) / NB)) if len(v) else np.array([], np.float32)
    edges.append(e.astype(np.float32)); nb.append(len(e) + 2)          # bins 0..len(e) + NaN bin len(e)+1
off = np.r_[0, np.cumsum(nb)[:-1]].astype(np.int64); F = int(np.sum(nb))
def binize(X):
    B = np.empty(X.shape, np.int16)
    for j in range(X.shape[1]):
        x = X[:, j]; b = np.searchsorted(edges[j], x, side="right"); b[~np.isfinite(x)] = len(edges[j]) + 1; B[:, j] = b
    return B
Btr, Bte = binize(Xtr), binize(Xte); del Xtr, Xte
log(f"binned: {F} one-hot features (mean {F / len(cols):.1f} bins/col)")
offt = torch.from_numpy(off)


class FM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.b = torch.nn.Parameter(torch.tensor([float(np.log(ytr.mean() / (1 - ytr.mean())))]))
        self.w = torch.nn.Embedding(F, 1); torch.nn.init.zeros_(self.w.weight)
        self.v = torch.nn.Embedding(F, K) if MODEL == "fm" else None
        if self.v is not None: torch.nn.init.normal_(self.v.weight, std=0.01)
    def forward(self, idx):
        z = self.b + self.w(idx).sum((1, 2))
        if self.v is not None:
            V = self.v(idx); z = z + 0.5 * (V.sum(1).pow(2) - V.pow(2).sum(1)).sum(1)
        return z


m = FM(); opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD); lossf = torch.nn.BCEWithLogitsLoss()
def predict(B):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(B), 65536):
            out.append(m(torch.from_numpy(B[i:i + 65536].astype(np.int64)) + offt).numpy())
    m.train(); return np.concatenate(out)
yt = torch.from_numpy(ytr)
for ep in range(EPOCHS):
    perm = np.random.permutation(len(Btr)); tot = 0.0
    for i in range(0, len(perm), BS):
        bi = perm[i:i + BS]; idx = torch.from_numpy(Btr[bi].astype(np.int64)) + offt
        loss = lossf(m(idx), yt[bi]); opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(bi)
    msg = f"epoch {ep + 1}/{EPOCHS} train loss {tot / len(perm):.5f}"
    if MODE == "val": pv = predict(Bte); msg += f" | val AUC {roc_auc_score(yte, pv):.5f}"
    log(msg)
p = predict(Bte)
if MODE == "val":
    P = np.load("adx/pool_rg/pool_r6_rg.npz"); va = P["va_rowidx"]
    rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy()
    keys = rid[va].astype(str)
    pp = pl.DataFrame({"rowid": keys}).join(pl.DataFrame({"rowid": rte.astype(str), "pred": p}), on="rowid", how="left", maintain_order="left")["pred"].to_numpy().astype(float)
    miss = np.isnan(pp); pp[miss] = np.nanmedian(pp)
    ypool = P["y_va"] if "y_va" in P else None
    log(f"VAL r87{MODEL} seed {SEED}: frame AUC {roc_auc_score(yte, p):.5f}; pool rows {len(pp):,}, {miss.sum()} filled"
        + (f", pool AUC {roc_auc_score(ypool, pp):.5f}" if ypool is not None else ""))
    np.save(f"{OUT}/r87{MODEL}{os.environ.get("TAG", "")}_va_seed{SEED}.npy", pp.astype(np.float32)); np.save(f"{OUT}/r87_Rva.npy", va)
else:
    np.save(f"{OUT}/r87{MODEL}_ev_seed{SEED}.npy", p.astype(np.float32)); np.save(f"{OUT}/r87_ev_rowid.npy", rte.astype(str))
    log(f"FINAL r87{MODEL} seed {SEED}: {len(p):,} eval rows")
