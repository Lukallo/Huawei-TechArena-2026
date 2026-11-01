#!/usr/bin/env python3
"""Round 7 R3: Russ-YANG choice head (data/rg/repo/choice_head.py: softmax over 10 candidates + no-click, EMA), run in
less memory. Same model, loss, optimiser, epochs, inputs (cached rg4 frames + gen + event aggs) and preprocessing
(sign-log, train mean/std, nulls -> 0 plus null indicators). Only the data path changes: frames are streamed one at a
time into a preallocated float32 tensor and the train statistics are accumulated per frame, instead of concatenating
every frame (which ran out of memory twice at about 10 GB).

  python r7_rg_choice.py --mode val    --seed 0 --out data/rg/repo/data/feat/choice_r7_val_s0.parquet
  python r7_rg_choice.py --mode submit --seed 0 --out data/rg/repo/data/feat/choice_r7_eval_s0.parquet
Writes rowid, event, clicked, p_choice and pred (= p_choice, for r7_rg_fam.py).
"""
import argparse
import copy
import gc
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RG = os.path.join(ROOT, "data", "rg", "repo")
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["val", "submit"], default="val")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--days", type=int, default=3)
ap.add_argument("--val-cutoff", type=int, default=1737676800)
ap.add_argument("--tag", default="rg4")
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--ema", type=float, default=0.999)
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out_path = os.path.abspath(a.out)
os.chdir(RG); sys.path.insert(0, RG)

import polars as pl  # noqa: E402
import torch  # noqa: E402

from choice_head import DIRECT, Head, labels, predict  # noqa: E402
from common import auc  # noqa: E402
from features import feature_cols  # noqa: E402
from train_lgb import add_event_aggs, add_gen, frame_path, frame_specs  # noqa: E402

torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(10)
train_specs, score_spec = frame_specs(a.mode, a.days, "both", a.val_cutoff)
load = lambda s: add_event_aggs(add_gen(pl.read_parquet(frame_path(a.tag, *s)), s[0])).sort("event", "rowid")
slog = lambda x: np.sign(x) * np.log1p(np.abs(x))
t0 = time.time()

# pass 1: column list, null columns, row counts and sum / sum of squares of the sign-log values (= nanmean, nanstd)
cols = None; nulls = set(); n_rows = []; S = Q = N = None
for s in train_specs:
    f = load(s)
    if cols is None:
        cols = feature_cols(f); S = np.zeros(len(cols)); Q = np.zeros(len(cols)); N = np.zeros(len(cols))
    assert feature_cols(f) == cols
    nulls |= {c for c in cols if f[c].null_count() > 0}
    for j0 in range(0, len(cols), 32):        # column blocks keep the temporaries small
        x = slog(f.select(cols[j0:j0 + 32]).cast(pl.Float32).to_numpy()).astype(np.float64)
        ok = ~np.isnan(x)
        S[j0:j0 + 32] += np.where(ok, x, 0).sum(0); Q[j0:j0 + 32] += np.where(ok, x * x, 0).sum(0); N[j0:j0 + 32] += ok.sum(0)
    n_rows.append(len(f)); del f; gc.collect()
null_cols = [c for c in cols if c in nulls]
mu = S / N; sd = np.sqrt(np.maximum(Q / N - mu * mu, 0)) + 1e-6
nf = len(cols) + len(null_cols)
print(f"pass 1: {sum(n_rows):,} train rows, {len(cols)} features + {len(null_cols)} null flags ({time.time() - t0:.0f}s)", flush=True)


def fill(f, dst):
    """choice_head.Prep.__call__ for one frame, written into dst [rows, nf] block by block."""
    for j0 in range(0, len(cols), 32):
        x = (slog(f.select(cols[j0:j0 + 32]).cast(pl.Float32).to_numpy()) - mu[j0:j0 + 32]) / sd[j0:j0 + 32]
        dst[:, j0:j0 + 32] = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if null_cols:
        dst[:, len(cols):] = f.select([pl.col(c).is_null() for c in null_cols]).to_numpy()


xtr = np.empty((sum(n_rows), nf), np.float32); ytr = []; at = 0
for s, n in zip(train_specs, n_rows):
    f = load(s); assert len(f) == n
    fill(f, xtr[at:at + n]); ytr.append(labels(f)); at += n
    del f; gc.collect()
xtr = xtr.reshape(-1, 10, nf); ytr = np.concatenate(ytr)
te = load(score_spec)
xte = np.empty((len(te), nf), np.float32); fill(te, xte); xte = xte.reshape(-1, 10, nf)
yte = (labels(te)[:, None] == np.arange(10)).reshape(-1) if a.mode == "val" else None
te = te.select("rowid", "event", "clicked"); gc.collect()
print(f"train events {len(xtr):,}, test events {len(xte):,}, {nf} inputs ({time.time() - t0:.0f}s)", flush=True)

m = Head(nf, [cols.index(c) for c in DIRECT if c in cols], a.hidden, "softmax11", "none")
ema = copy.deepcopy(m)
opt = torch.optim.Adam(m.parameters(), lr=a.lr, weight_decay=1e-6)
step = 0
for ep in range(a.epochs):
    t = time.time(); m.train()
    perm = np.random.permutation(len(xtr))
    for b in range(0, len(xtr), 1024):
        idx = perm[b:b + 1024]
        loss = m.loss(torch.from_numpy(xtr[idx]), torch.from_numpy(ytr[idx]))
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        decay = min(a.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), m.parameters()):
                pe.mul_(decay).add_(pm, alpha=1 - decay)
    msg = f"epoch {ep + 1}: loss {loss.item():.4f} ({time.time() - t:.0f}s)"
    if yte is not None:
        msg += f"  AUC raw {auc(yte, predict(m, xte)):.5f}  ema {auc(yte, predict(ema, xte)):.5f}"
    print(msg, flush=True)
p = predict(ema, xte)
te.with_columns(p_choice=pl.Series(p), pred=pl.Series(p)).write_parquet(out_path)
print(f"wrote {out_path} ({time.time() - t0:.0f}s)")
