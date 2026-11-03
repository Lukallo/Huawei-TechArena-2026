#!/usr/bin/env python3
"""osprey R84: listwise 11-way slate net (the J26 / r5b_slatenet_expo features-only recipe: per-candidate feature MLP -> 2-layer
self-attention ACROSS the 10 candidates -> head2(z, tok) + a pooled no-click utility, 11-way softmax NLL) on the Russ-YANG rg
frames (rgxg6 = rg features + rgx + G6), the inputs that carry best to the board but have only been fed to LightGBM.
  FRAMES=<dir with rgxg6_<c>_{day,first}_1737676800.parquet and rgxg6_1737676800_val_0.parquet> SEED=s EPOCHS=8 \
    python box/osprey_r84.py   -> <OUT>/r84_val_seed<s>.npy in POOL va_rowidx order (+ AUC vs the pool labels)
Rows: each frame's events of exactly 10 rows (as box/rggen_g6.py); features = every numeric column except rowid / event / clicked
(and any label-like column), signed-log1p + z-score from the TRAINING frames, clipped to +-5, NaN -> 0 (+ a missing flag per col).
"""
import glob
import os
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
F = os.environ["FRAMES"]; SEED = int(os.environ.get("SEED", 0)); EPOCHS = int(os.environ.get("EPOCHS", 8)); OUT = os.environ.get("OUT", F)
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(int(os.environ.get("N_THREADS", 20)))
VAL = f"{F}/score_1737676800_val_0.parquet"
TRS = sorted(set(glob.glob(f"{F}/train_*_day_1737676800.parquet") + glob.glob(f"{F}/train_*_first_1737676800.parquet")))
assert TRS and os.path.exists(VAL), (TRS, VAL)
DROP = {"rowid", "event", "user", "clicked", "label", "y", "target"}


def load(p, cols=None):
    d = pl.read_parquet(p).sort("event", "rowid") if "event" in pl.read_parquet_schema(p) else None
    cnt = d.group_by("event").len(); d = d.filter(pl.col("event").is_in(cnt.filter(pl.col("len") == 10)["event"])).sort("event", "rowid")
    if cols is None:
        cols = [c for c, t in d.schema.items() if c not in DROP and t.is_numeric()]
    X = d.select([pl.col(c).cast(pl.Float32) for c in cols]).to_numpy()
    return d["rowid"].cast(pl.String).to_numpy(), d["clicked"].to_numpy().astype(np.int8), X, cols


parts = [load(p) for p in TRS]; cols = parts[0][3]
parts = [parts[0]] + [load(p, cols) for p in TRS[1:]]
Xtr = np.concatenate([p[2] for p in parts]); ytr = np.concatenate([p[1] for p in parts])
rv, yv, Xv, _ = load(VAL, cols)
say(f"train frames {len(TRS)}: {len(ytr) // 10:,} events, {len(cols)} cols; val {len(yv) // 10:,} events")
tf = lambda a: np.sign(a) * np.log1p(np.abs(a))
miss_tr, miss_v = np.isnan(Xtr), np.isnan(Xv)
Xtr, Xv = tf(np.nan_to_num(Xtr)), tf(np.nan_to_num(Xv))
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr = np.clip((Xtr - mu) / sd, -5, 5); Xv = np.clip((Xv - mu) / sd, -5, 5)
mc = miss_tr.any(0)
Xtr = np.hstack([Xtr, miss_tr[:, mc]]).astype(np.float16); Xv = np.hstack([Xv, miss_v[:, mc]]).astype(np.float16)
nf = Xtr.shape[1]; say(f"features {nf} (+{int(mc.sum())} missing flags)")
Xtr_t = torch.from_numpy(Xtr.reshape(-1, 10, nf)); Xv_t = torch.from_numpy(Xv.reshape(-1, 10, nf))
Ytr = ytr.reshape(-1, 10); tgt = torch.from_numpy(np.where(Ytr.sum(1) > 0, Ytr.argmax(1), 10).astype(np.int64))


class Net(nn.Module):
    def __init__(self, nf, d=int(os.environ.get("D", 64)), dr=0.1):
        super().__init__()
        lay = lambda: nn.TransformerEncoderLayer(d, 4, 4 * d, dr, batch_first=True, norm_first=True)
        self.feat = nn.Sequential(nn.Linear(nf, 256), nn.GELU(), nn.Dropout(dr), nn.Linear(256, d))
        self.slate = nn.TransformerEncoder(lay(), 2)
        self.head = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))
        self.nc = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        tok = self.feat(x.float()); z = self.slate(tok)
        out = self.head(torch.cat([z, tok], -1)).squeeze(-1)
        return torch.cat([out, self.nc(torch.cat([z.mean(1), z.max(1).values], -1))], 1)


def predict(m, X, bs=4096):
    m.eval(); o = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            o.append(torch.softmax(m(X[s:s + bs]), 1)[:, :10].numpy())
    return np.concatenate(o).ravel()


m = Net(nf); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); n = len(Xtr_t); bs = 512
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * ((n + bs - 1) // bs), pct_start=0.1)
for ep in range(EPOCHS):
    m.train(); perm = torch.randperm(n); tot = 0.0; te = time.time()
    for s in range(0, n, bs):
        i = perm[s:s + bs]; loss = nn.functional.cross_entropy(m(Xtr_t[i]), tgt[i])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item() * len(i)
    pv = predict(m, Xv_t); np.save(f"{OUT}/r84_frameval_seed{SEED}.npy", pv); say(f"epoch {ep + 1}/{EPOCHS} loss {tot / n:.5f} ({time.time() - te:.0f}s)  frame-val AUC {roc_auc_score(yv, pv):.5f}")
# map to the pool val rows (as box/drivers/j24.sh: train.csv rowid[va_rowidx])
P = np.load("adx/pool_rg/pool_r6_rg.npz")
rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy()
keys = rid[P["va_rowidx"]].astype(str)
pp = pl.DataFrame({"rowid": keys}).join(pl.DataFrame({"rowid": rv, "pred": pv}), on="rowid", how="left")["pred"].to_numpy().astype(float)
miss = np.isnan(pp).mean(); say(f"pool val rows matched {1 - miss:.4f}")
assert miss < 1e-3, "too many pool val rows missing from the frame"
pp = np.where(np.isnan(pp), np.nanmedian(pp), pp); say(f"filled {int(np.isnan(pp).sum() + round(miss * len(pp)))} missing pool rows (same-minute tie-breaks, as box5) with the median")
np.save(f"{OUT}/r84_val_seed{SEED}.npy", pp); say(f"pool-order val AUC {roc_auc_score(P['y_va'], pp):.5f} -> {OUT}/r84_val_seed{SEED}.npy")
print("R84_DONE")
