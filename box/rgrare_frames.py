#!/usr/bin/env python3
"""QUEUE J45 (box1): J40d's rare-item columns (box/box5_j40d_cols.py, commit 1a8ebb7: clicker centroids on the lineage's
sphere items + full 50k EASE on the click pairs < c) for every Russ-YANG rg4 frame, computed at that frame's OWN cutoff
c, keyed by rowid; merged with rgxg6_ into rgxg6rare_ (the --extra of r7_rg_lgbx.py). Same math as J40d's cut(), rows =
the rg frame rows instead of a lineage cache. Sphere items: box1's K24 lineage (box/work/k24/sphfit_c<c>_k24_lw.npy).
  python box/rgrare_frames.py <cutoff>       (run from the box repo root; ~20 GB RAM for EASE)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp
from scipy.linalg import lapack

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
NU, NI, LAM = 54456, 50000, 1000.0
c = int(sys.argv[1]); F = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/data/feat"
TRAIN_CSV = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv"
frames = [(t, e) for e in (1737676800, 1737936000) for t in ("day", "first") if c < e and os.path.exists(f"{F}/rg4_{c}_{t}_{e}.parquet")]
frames += [(t, 0) for t in ("val", "eval") if os.path.exists(f"{F}/rg4_{c}_{t}_0.parquet")]
todo = [(t, e) for t, e in frames if not os.path.exists(f"{F}/rgxg6rare_{c}_{t}_{e}.parquet") and os.path.exists(f"{F}/rgxg6_{c}_{t}_{e}.parquet")]
if not todo:
    say(f"cutoff {c}: nothing to do"); sys.exit(0)
Tz = np.load("data/train.npz"); Ez = np.load("data/eval.npz")
TB = {k: Tz[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
EB = {k: Ez[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "h_off", "h_item", "h_ts", "r_rowid")}
pre = (TB["e_ts"] < c)[TB["r_ev"]]; ck = pre & (TB["r_click"] == 1)
hu = np.r_[np.repeat(TB["e_user"], np.diff(TB["h_off"])), np.repeat(EB["e_user"], np.diff(EB["h_off"]))]
hi = np.r_[TB["h_item"], EB["h_item"]]; ht = np.r_[TB["h_ts"], EB["h_ts"]]; hk = ht < c
cl = pd.DataFrame({"u": np.r_[hu[hk], TB["r_user"][ck]], "i": np.r_[hi[hk], TB["r_item"][ck]],
                   "t": np.r_[ht[hk], TB["e_ts"][TB["r_ev"][ck]]]}).drop_duplicates()
assert (cl.t.values < c).all()
cu, ci = cl.u.values.astype(np.int64), cl.i.values.astype(np.int64)
V = np.load(f"box/work/k24/sphfit_c{c}_k24_lw.npy").astype(np.float64)
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
Us = np.zeros((NU, V.shape[1])); np.add.at(Us, cu, V[ci]); U = unit(Us)
pairs = np.unique(cu * NI + ci); pu, pi = pairs // NI, pairs % NI
S = np.zeros((NI, V.shape[1])); np.add.at(S, pi, U[pu]); n_i = np.bincount(pi, minlength=NI).astype(float)
X = sp.csr_matrix((np.ones(len(pu)), (pu, pi)), shape=(NU, NI))
G = (X.T @ X).toarray(); G[np.diag_indices(NI)] += LAM
cc_, info = lapack.dpotrf(G, lower=0, overwrite_a=1, clean=1); assert info == 0; del G
P, info = lapack.dpotri(cc_, lower=0, overwrite_c=1); assert info == 0; del cc_
for j0 in range(0, NI, 2000):
    j1 = min(j0 + 2000, NI); P[j0:j1, :j0] = P[:j0, j0:j1].T
    P[j0:j1, j0:j1] = np.triu(P[j0:j1, j0:j1]) + np.triu(P[j0:j1, j0:j1], 1).T
dP = np.diag(P).copy(); P /= -dP[None, :]; P[np.diag_indices(NI)] = 0.0; B = P
say(f"cutoff {c}: clicks {len(cl):,}, pairs {len(pairs):,}, EASE ready")
rid_tr = pl.scan_csv(TRAIN_CSV, schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
pos_tr = pl.DataFrame({"rowid": rid_tr, "r": np.arange(len(rid_tr))})
pos_ev = pl.DataFrame({"rowid": EB["r_rowid"].astype(str), "r": np.arange(len(EB["r_rowid"]))})
for t, e in todo:
    tb = EB if t == "eval" else TB
    fr = pl.read_parquet(f"{F}/rg4_{c}_{t}_{e}.parquet", columns=["rowid"]).join(pos_ev if t == "eval" else pos_tr, on="rowid", how="left")
    assert fr["r"].null_count() == 0; R = fr["r"].to_numpy().astype(np.int64)
    ev = tb["r_ev"][R].astype(np.int64); u = tb["r_user"][R].astype(np.int64); i = tb["r_item"][R].astype(np.int64)
    assert (tb["e_ts"][ev] >= c).all(), "scored rows before the cutoff"
    own = np.isin(u * NI + i, pairs); Sl = S[i] - np.where(own[:, None], U[u], 0.0); nl = n_i[i] - own
    cc = np.where(nl > 0, (U[u] * unit(Sl)).sum(1), 0.0); gap = np.where(nl > 0, cc - (U[u] * V[i]).sum(1), 0.0)
    ue, rp = np.unique(ev, return_inverse=True); ho = tb["h_off"]
    cnt = ho[ue + 1] - ho[ue]; hidx = np.repeat(ho[ue], cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    keep = tb["h_ts"][hidx] < c; hev = np.repeat(np.arange(len(ue)), cnt)[keep]; hit = tb["h_item"][hidx][keep].astype(np.int64)
    nh = np.bincount(hev, minlength=len(ue)); st = np.cumsum(nh) - nh
    n_r = nh[rp]; rep = np.repeat(np.arange(len(R)), n_r)
    hsel = np.repeat(st[rp], n_r) + (np.arange(n_r.sum()) - np.repeat(np.cumsum(n_r) - n_r, n_r))
    es = np.bincount(rep, B[hit[hsel], i[rep]], minlength=len(R))
    D = pd.DataFrame({"e": ev, "cc": cc, "es": es}); g = D.groupby("e")
    cols = {"rr_cc_cos": cc, "rr_cc_n": nl, "rr_cc_gap": gap, "rr_cc_rk": g["cc"].rank(pct=True).values,
            "rr_ease": es, "rr_ease_rk": g["es"].rank(pct=True).values, "rr_ease_n": n_r}
    df = pl.DataFrame({"rowid": fr["rowid"], **{k: np.asarray(v, np.float32) for k, v in cols.items()}})
    x = pl.read_parquet(f"{F}/rgxg6_{c}_{t}_{e}.parquet"); n0 = len(x)
    m = x.join(df, on="rowid", how="left"); assert len(m) == n0 and m["rr_cc_cos"].null_count() == 0
    m.write_parquet(f"{F}/rgxg6rare_{c}_{t}_{e}.parquet")
    say(f"cutoff {c} {t}_{e}: {n0:,} rows, own {own.mean():.4f}, no clicker {(nl <= 0).mean():.4f}, hist/row {n_r.mean():.1f} -> rgxg6rare")
