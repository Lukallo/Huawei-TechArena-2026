# Round 7 rinse discoverer, idea "zero-build families": the Russ-YANG raw scores that already exist for val AND eval
# (gen_p / gen_dot from gen_features.py, ch_p from choice_model.py, wals9_dotavg, wals8b_dot, als10_dotavg) entered
# as families in the 10-family rg greedy. Same event-half folds as r6_team_greedy.py. Light (< 1 GB).
import time

import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time(); D = "data"; FEAT = f"{D}/rg/repo/data/feat"
say = lambda *a: print(f"[{time.time() - t0:4.0f}s]", *a, flush=True)
T = np.load(f"{D}/train.npz"); nT = len(T["r_ev"])
mR = np.load(f"{D}/ovn_Rva.npy"); keep = np.isin(mR, np.load(f"{D}/luka_v94/data/s4_Rva.npy")); R = mR[keep]
y = np.load(f"{D}/ovn_yva.npy")[keep].astype(int)
rk = lambda s: rankdata(s) / len(s)
F = {"tsfx24g": "pt2tsx24g_pva_bag", "mnlx_lsf_k24_seed0": "pt2lsx24g_mnlx_lsf_k24_va_seed0",
     "mnlx_tsf_k16_seed0": "pt2tsx16g_mnlx_tsf_k16_va_seed0", "mnlx_tsf_k20_seed0": "pt2tsx20g_mnlx_tsf_k20_va_seed0",
     "mnlx_warm_k12_seed0": "pt2wk12_mnlx_warm_k12_va_seed0", "tsfxw14g": "pt2wbx14g_pva_bag",
     "tsfx20g": "pt2tsx20g_pva_bag", "tsfx16g": "pt2tsx16g_pva_bag", "lsfx24g": "pt2lsx24g_pva_bag",
     "rglgb": "pt2rglgb_pva_bag"}
names = list(F); XR = np.column_stack([rk(np.load(f"{D}/{F[n]}.npy")[keep]) for n in names])

# map rg val-frame / gen columns to our kept rows, via a lazily filtered rows.parquet (row index = train.npz row)
vf = pl.read_parquet(f"{FEAT}/rg4_1737676800_val_0.parquet",
                     columns=["rowid", "ch_p", "wals9_dotavg", "wals8b_dot", "als10_dotavg", "ui_noclick"])
vf = vf.join(pl.read_parquet(f"{FEAT}/gen_1737676800.parquet").filter(pl.col("rowid").is_in(vf["rowid"].implode())),
             on="rowid", how="left")
idx = (pl.scan_parquet(f"{D}/rg/repo/data/rows.parquet").select("rowid", "clicked").with_row_index("r")
       .filter(pl.col("rowid").is_in(vf["rowid"].implode())).collect())
assert (idx["clicked"].to_numpy() == T["r_click"][idx["r"].to_numpy()]).all(), "rows.parquet order != train.npz"
vf = vf.join(idx.select("rowid", "r"), on="rowid")
inv = np.full(nT, -1, np.int64); inv[R] = np.arange(len(R)); ii = inv[vf["r"].to_numpy()]; ok = ii >= 0
RAW = ["gen_p", "gen_dot", "ch_p", "wals9_dotavg", "wals8b_dot", "als10_dotavg"]
X = {}
for c in RAW:
    a = np.full(len(R), np.nan); a[ii[ok]] = vf[c].to_numpy()[ok].astype(float)
    a = np.nan_to_num(a, nan=np.nanmean(a)); X[c] = rk(a)
    say(f"{c:14s} AUC {AUC(y, a):.5f}  missing {(~np.isfinite(a)).sum()}")
del vf, idx, inv

npos = y.sum(); nneg = len(y) - npos


def fauc(s, yy):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    p = yy.sum(); return (r[yy == 1].sum() - p * (p + 1) / 2) / (p * (len(yy) - p))


def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        best = max(range(X.shape[1]), key=lambda j: fauc((cur * t + X[:, j]) / (t + 1), yy))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt


nE = len(y) // 10; rng = np.random.default_rng(0); HALVES = []
for rep in range(2):
    h = np.repeat(rng.random(nE) < 0.5, 10); HALVES += [h, ~h]


def heldout(X):
    out = []
    for tr in HALVES:
        w = caruana(X[tr], y[tr]); out.append(AUC(y[~tr], X[~tr] @ w / w.sum()))
    return np.array(out)


base = heldout(XR); say(f"current 10 held-out {base.mean():.5f} {np.round(base, 5)}")
for c in RAW:
    d = heldout(np.c_[XR, X[c]]) - base
    w = caruana(np.c_[XR, X[c]], y)
    say(f"+ {c:14s} {d.mean():+.6f} folds {np.round(d, 6)} ({(d > 0).sum()}/4)  full-val weight {int(w[-1])}/48")
d = heldout(np.c_[XR, np.column_stack([X[c] for c in RAW])]) - base
say(f"+ all six raw    {d.mean():+.6f} folds {np.round(d, 6)} ({(d > 0).sum()}/4)")
say("done")
