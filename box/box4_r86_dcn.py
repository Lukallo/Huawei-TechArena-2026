#!/usr/bin/env python3
"""box4 R86: DCN-v2 POINTWISE member on the Russ-YANG rg frames (Marsellus 19:42; round 5 = non-tree learners on the taste-free
rg frames, the recipe that made R84 move combo13s). Frames = box1's model-ready exports (r84v_* val side / r84s_* final side; 277
feature cols + rowid / event / clicked). Rows = events of exactly 10 (as osprey_r84 / rggen_g6).
  inputs   every numeric column except rowid / event / user / clicked (same as osprey_r84); RANK-GAUSS (sklearn QuantileTransformer
           -> normal, fitted on the TRAINING frames, 2000 quantiles, 1M-row subsample), NaN -> 0 after the transform + one missing
           flag per column that has NaNs in training
  model    DCN-v2 parallel: cross network x_{l+1} = x0 * (W_l x_l + b_l) + x_l (full-rank W, depth 3) || deep MLP 512-256 (GELU,
           dropout 0.1); concat -> linear -> logit; BCE per row (pointwise)
  training AdamW lr 1e-3 wd 1e-5, batch 4096 rows, up to 12 epochs, EARLY STOP on a held-out 10 % of training EVENTS (patience 2,
           best held-out logloss restored); no val labels used for any choice
  output   MODE=val: pool va_rowidx order (rowid join through train.csv, as osprey_r84; < 0.1 % missing tie-break rows filled with
           the median) -> {OUT}/r86_val_seed<s>.npy; MODE=final: eval rows in frame order + their rowids -> r86_ev_seed<s>.npy / r86_ev_rowid.npy
  MODE=val FRAMES=box/work/r84v PFX=r84v_ SEED=1 NT=48 OUT=box/work/box4_r86 python box/box4_r86_dcn.py
"""
import glob
import os
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import QuantileTransformer

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
MODE = os.environ.get("MODE", "val"); F = os.environ["FRAMES"]; PFX = os.environ.get("PFX", "r84v_"); SEED = int(os.environ.get("SEED", 1))
OUT = os.environ.get("OUT", "box/work/box4_r86"); os.makedirs(OUT, exist_ok=True); NT = int(os.environ.get("NT", 48))
EPOCHS = int(os.environ.get("EPOCHS", 12)); BS = int(os.environ.get("BS", 4096)); DEPTH = int(os.environ.get("DEPTH", 3))
LR = float(os.environ.get("LR", 1e-3)); DRP = float(os.environ.get("DROP", 0.1)); WD = float(os.environ.get("WD", 1e-5)); TAG = os.environ.get("TAG", "")
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(NT)
CUT = 1737676800 if MODE == "val" else 1737936000
SCORE = f"{F}/{PFX}score_{CUT}_{'val' if MODE == 'val' else 'eval'}_0.parquet"
TRS = sorted(glob.glob(f"{F}/{PFX}train_*_day_{CUT}.parquet") + glob.glob(f"{F}/{PFX}train_*_first_{CUT}.parquet"))
assert TRS and os.path.exists(SCORE), (TRS, SCORE)
DROP = {"rowid", "event", "user", "clicked", "label", "y", "target"}


def load(p, cols=None):
    d = pl.read_parquet(p); cnt = d.group_by("event").len()
    d = d.filter(pl.col("event").is_in(cnt.filter(pl.col("len") == 10)["event"])).sort("event", "rowid")
    if cols is None:
        cols = [c for c, t in d.schema.items() if c not in DROP and t.is_numeric()]
    X = d.select([pl.col(c).cast(pl.Float32) for c in cols]).to_numpy()
    y = d["clicked"].fill_null(0).to_numpy().astype(np.int8)
    return d["rowid"].cast(pl.String).to_numpy(), y, X, cols


parts = [load(TRS[0])]; cols = parts[0][3]; parts += [load(p, cols) for p in TRS[1:]]
Xtr = np.concatenate([p[2] for p in parts]); ytr = np.concatenate([p[1] for p in parts]); del parts
rv, yv, Xv, _ = load(SCORE, cols)
say(f"{MODE}: train frames {len(TRS)}: {len(ytr) // 10:,} events, {len(cols)} cols; score {len(rv) // 10:,} events")
ninf = int(np.isinf(Xtr).sum()); Xtr[np.isinf(Xtr)] = np.nan; Xv[np.isinf(Xv)] = np.nan   # +-inf in some rg cols -> missing
say(f"+-inf cells in training frames set to NaN: {ninf:,}")
miss_tr, miss_v = np.isnan(Xtr), np.isnan(Xv); mc = miss_tr.any(0)
qt = QuantileTransformer(n_quantiles=2000, output_distribution="normal", subsample=1_000_000, random_state=0, copy=False)
qt.fit(Xtr[np.random.default_rng(0).choice(len(Xtr), min(1_000_000, len(Xtr)), replace=False)])
Xtr = np.nan_to_num(qt.transform(Xtr)); Xv = np.nan_to_num(qt.transform(Xv))
Xtr = np.hstack([Xtr, miss_tr[:, mc]]).astype(np.float32); Xv = np.hstack([Xv, miss_v[:, mc]]).astype(np.float32); del miss_tr, miss_v
nf = Xtr.shape[1]; say(f"inputs {nf} (= {len(cols)} rank-gauss + {int(mc.sum())} missing flags)")
# held-out 10 % of training EVENTS for early stopping
ne = len(Xtr) // 10; hold = np.zeros(ne, bool); hold[np.random.default_rng(SEED).choice(ne, ne // 10, replace=False)] = True
hr = np.repeat(hold, 10)
Xa, ya, Xh, yh = torch.from_numpy(Xtr[~hr]), torch.from_numpy(ytr[~hr].astype(np.float32)), torch.from_numpy(Xtr[hr]), ytr[hr]
Xv_t = torch.from_numpy(Xv); del Xtr


class DCN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.cross = nn.ModuleList([nn.Linear(n, n) for _ in range(DEPTH)])
        self.deep = nn.Sequential(nn.Linear(n, 512), nn.GELU(), nn.Dropout(DRP), nn.Linear(512, 256), nn.GELU(), nn.Dropout(DRP))
        self.out = nn.Linear(n + 256, 1)

    def forward(self, x0):
        x = x0
        for lin in self.cross:
            x = x0 * lin(x) + x
        return self.out(torch.cat([x, self.deep(x0)], 1)).squeeze(-1)


def predict(m, X, bs=65536):
    m.eval(); o = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            o.append(torch.sigmoid(m(X[s:s + bs])).numpy())
    return np.concatenate(o)


m = DCN(nf); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD); n = len(Xa)
best, best_state, bad = 1e9, None, 0
for ep in range(EPOCHS):
    m.train(); perm = torch.randperm(n); tot = 0.0; te = time.time()
    for s in range(0, n, BS):
        i = perm[s:s + BS]; loss = nn.functional.binary_cross_entropy_with_logits(m(Xa[i]), ya[i])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += loss.item() * len(i)
    ph = predict(m, Xh); hl = log_loss(yh, np.clip(ph, 1e-7, 1 - 1e-7)); msg = f"epoch {ep + 1} train {tot / n:.5f} held-out {hl:.5f} ({time.time() - te:.0f}s)"
    if MODE == "val":
        msg += f"  [info] frame-val AUC {roc_auc_score(yv, predict(m, Xv_t)):.5f}"
    if hl < best - 1e-5:
        best, best_state, bad = hl, {k: v.clone() for k, v in m.state_dict().items()}, 0
    else:
        bad += 1
    say(msg + (" *" if bad == 0 else ""))
    if bad >= 2:
        break
m.load_state_dict(best_state); pv = predict(m, Xv_t); assert np.isfinite(pv).all()
if MODE == "val":
    say(f"best held-out {best:.5f}; frame-val AUC {roc_auc_score(yv, pv):.5f}")
    P = np.load("adx/pool_rg/pool_r6_rg.npz")
    rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy()
    keys = rid[P["va_rowidx"]].astype(str)
    pp = pl.DataFrame({"rowid": keys}).join(pl.DataFrame({"rowid": rv, "pred": pv.astype(float)}), on="rowid", how="left")["pred"].to_numpy().astype(float)
    miss = np.isnan(pp).mean(); assert miss < 1e-3, f"pool val rows missing {miss}"
    pp = np.where(np.isnan(pp), np.nanmedian(pp), pp)
    np.save(f"{OUT}/r86{TAG}_val_seed{SEED}.npy", pp.astype(np.float32))
    say(f"pool-order val AUC {roc_auc_score(P['y_va'], pp):.5f} (missing filled {miss:.1e}) -> {OUT}/r86_val_seed{SEED}.npy")
else:
    np.save(f"{OUT}/r86_ev_seed{SEED}.npy", pv.astype(np.float32)); np.save(f"{OUT}/r86_ev_rowid.npy", rv.astype(str))
    say(f"final seed {SEED}: {len(pv):,} eval rows, mean p {pv.mean():.4f} -> {OUT}/r86_ev_seed{SEED}.npy (+ rowids)")
print("R86_DONE")
