#!/usr/bin/env python3
"""J40d (box5): rare-item columns for the J26 MNL frame, per block cutoff, on a fam2.sh lineage cache.

STEP=cut DAY=d (1..7): cutoff c = T0 + d days. Clicks < c = train clicked rows with e_ts < c + train/eval history entries
with h_ts < c, deduped on (u, i, t) as box/box3_j29.py. Columns for every cache row whose block / test set uses cutoff c
(val: training block d for d <= 3, test rows at C4; final: block d for d <= 6, test rows at C7):
  (a) J29 clicker centroids with this lineage's sphere items at c (sphfit_c<c>_k<K>_lw.npy): U_w = unit mean of V over w's
      clicks; c_i = unit sum of U_w over the distinct clickers of i, leave-one-out of the scored user; cc_cos, cc_n, cc_gap
      (= cc_cos - U_u.V_i), cc_rk (within-event pct rank of cc_cos). No clicker -> cc_cos = cc_gap = 0, cc_n = 0.
  (b) full 50k-item EASE on the distinct (user, item) click pairs < c: B = I - P diag(1/diag P), P = (X'X + LAM I)^-1
      (Cholesky, float64), diag(B) = 0. ease = sum over the scored event's history items with h_ts < c of B[h, i];
      ease_rk = within-event pct rank; ease_n = number of those history items.
  Asserts: scored rows have event time >= c; every click / history entry used has time < c.
  -> W/part_c<d>.npz (per mode-part arrays: idx into that part's rows + the 7 columns)
STEP=assemble MODE=val|final -> OUT npz {Ftr, Ate, names, Rtr, Rte, mode} (box3_g5_extra layout; rows = the cache rows).
  CACHE=box/work/k16 K=16 W=box/work/box5_j40d [LAM=1000] python box/box5_j40d_cols.py
"""
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import lapack

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000
STEP = os.environ["STEP"]; CACHE = os.environ["CACHE"]; K = int(os.environ["K"]); W = os.environ["W"]
LAM = float(os.environ.get("LAM", 1000)); os.makedirs(W, exist_ok=True)
NAMES = ["cc_cos", "cc_n", "cc_gap", "cc_rk", "ease", "ease_rk", "ease_n"]
Tz = np.load("data/train.npz"); Ez = np.load("data/eval.npz")
TB = {k: Tz[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
EB = {k: Ez[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "h_off", "h_item", "h_ts")}


def blocks(Rtr):
    ets = TB["e_ts"][TB["r_ev"]][Rtr]; blk = np.zeros(len(Rtr), int)
    for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
        blk[s:] = b + 1
    return blk


def parts_for(d):
    """[(part key, table, row ids into that table, positions in the part)] scored at cutoff day d."""
    out = []
    for mode, pre, ntr, tday in (("val", "v_", 3, 4), ("final", "final_", 6, 7)):
        Rtr = np.load(f"{CACHE}/{pre}Rtr.npy").astype(np.int64); blk = blocks(Rtr)
        assert np.unique(blk).tolist() == list(range(1, ntr + 1)), f"{mode} blocks"
        if d <= ntr:
            pos = np.flatnonzero(blk == d); out.append((f"{mode}_tr", TB, Rtr[pos], pos))
        if d == tday:
            Rte = np.load(f"{CACHE}/{'v_Rva' if mode == 'val' else 'final_Rev'}.npy").astype(np.int64)
            out.append((f"{mode}_te", TB if mode == "val" else EB, Rte, np.arange(len(Rte))))
    return out


def ease_B(pu, pi):
    X = sp.csr_matrix((np.ones(len(pu)), (pu, pi)), shape=(NU, NI))
    G = (X.T @ X).toarray(); G[np.diag_indices(NI)] += LAM
    c, info = lapack.dpotrf(G, lower=0, overwrite_a=1, clean=1); assert info == 0, f"potrf {info}"; del G
    P, info = lapack.dpotri(c, lower=0, overwrite_c=1); assert info == 0, f"potri {info}"; del c
    for j0 in range(0, NI, 2000):                                              # dpotri fills the upper triangle only:
        j1 = min(j0 + 2000, NI); P[j0:j1, :j0] = P[:j0, j0:j1].T             # mirror it in place, block by block
        P[j0:j1, j0:j1] = np.triu(P[j0:j1, j0:j1]) + np.triu(P[j0:j1, j0:j1], 1).T
    dP = np.diag(P).copy(); P /= -dP[None, :]; P[np.diag_indices(NI)] = 0.0
    return P                                                                   # B


def cut(d):
    c = T0 + d * DAY
    pre = (TB["e_ts"] < c)[TB["r_ev"]]; ck = pre & (TB["r_click"] == 1)
    hu = np.r_[np.repeat(TB["e_user"], np.diff(TB["h_off"])), np.repeat(EB["e_user"], np.diff(EB["h_off"]))]
    hi = np.r_[TB["h_item"], EB["h_item"]]; ht = np.r_[TB["h_ts"], EB["h_ts"]]; hk = ht < c
    cl = pd.DataFrame({"u": np.r_[hu[hk], TB["r_user"][ck]], "i": np.r_[hi[hk], TB["r_item"][ck]],
                       "t": np.r_[ht[hk], TB["e_ts"][TB["r_ev"][ck]]]}).drop_duplicates()
    assert (cl.t.values < c).all()
    cu, ci = cl.u.values.astype(np.int64), cl.i.values.astype(np.int64)
    V = np.load(f"{CACHE}/sphfit_c{c}_k{K}{os.environ.get('SPHFIT_TAG', '_lw')}.npy").astype(np.float64)
    unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    Us = np.zeros((NU, V.shape[1])); np.add.at(Us, cu, V[ci]); U = unit(Us)
    pairs = np.unique(cu * NI + ci); pu, pi = pairs // NI, pairs % NI
    S = np.zeros((NI, V.shape[1])); np.add.at(S, pi, U[pu]); n_i = np.bincount(pi, minlength=NI).astype(float)
    say(f"day {d}: clicks {len(cl):,}, distinct pairs {len(pairs):,}, items with clicks {(n_i > 0).sum():,}")
    B = ease_B(pu, pi); say(f"day {d}: EASE B ready (lambda {LAM:g})")
    res = {}
    for key, tb, R, pos in parts_for(d):
        ev = tb["r_ev"][R].astype(np.int64); u = tb["r_user"][R].astype(np.int64); i = tb["r_item"][R].astype(np.int64)
        assert (tb["e_ts"][ev] >= c).all(), f"{key}: scored rows before the cutoff"
        own = np.isin(u * NI + i, pairs); Sl = S[i] - np.where(own[:, None], U[u], 0.0); nl = n_i[i] - own
        cc = np.where(nl > 0, (U[u] * unit(Sl)).sum(1), 0.0); gap = np.where(nl > 0, cc - (U[u] * V[i]).sum(1), 0.0)
        # EASE: sum over the event's history entries with h_ts < c
        ue, rp = np.unique(ev, return_inverse=True); ho = tb["h_off"]
        cnt = ho[ue + 1] - ho[ue]; hidx = np.repeat(ho[ue], cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        keep = tb["h_ts"][hidx] < c; hev = np.repeat(np.arange(len(ue)), cnt)[keep]; hit = tb["h_item"][hidx][keep].astype(np.int64)
        nh = np.bincount(hev, minlength=len(ue)); st = np.cumsum(nh) - nh
        n_r = nh[rp]; rep = np.repeat(np.arange(len(R)), n_r)
        hsel = np.repeat(st[rp], n_r) + (np.arange(n_r.sum()) - np.repeat(np.cumsum(n_r) - n_r, n_r))
        es = np.bincount(rep, B[hit[hsel], i[rep]], minlength=len(R))
        D = pd.DataFrame({"e": ev, "cc": cc, "es": es}); g = D.groupby("e")
        cols = np.column_stack([cc, nl, gap, g["cc"].rank(pct=True).values, es, g["es"].rank(pct=True).values, n_r]).astype(np.float32)
        res[f"{key}_pos"] = pos; res[f"{key}_X"] = cols
        say(f"day {d} {key}: {len(R):,} rows, own-click {own.mean():.4f}, no clicker {(nl <= 0).mean():.4f}, "
            f"hist/row {n_r.mean():.1f}, ease mean {es.mean():.4f}")
    np.savez(f"{W}/part_c{d}.npz", **res); say(f"day {d}: wrote {W}/part_c{d}.npz")


def assemble(mode):
    pre, ntr, tday = (("v_", 3, 4) if mode == "val" else ("final_", 6, 7))
    Rtr = np.load(f"{CACHE}/{pre}Rtr.npy").astype(np.int64)
    Rte = np.load(f"{CACHE}/{'v_Rva' if mode == 'val' else 'final_Rev'}.npy").astype(np.int64)
    Ftr = np.full((len(Rtr), len(NAMES)), np.nan, np.float32); Ate = np.full((len(Rte), len(NAMES)), np.nan, np.float32)
    for d in range(1, max(ntr, tday) + 1):
        z = np.load(f"{W}/part_c{d}.npz")
        if f"{mode}_tr_pos" in z.files:
            Ftr[z[f"{mode}_tr_pos"]] = z[f"{mode}_tr_X"]
        if f"{mode}_te_pos" in z.files:
            Ate[z[f"{mode}_te_pos"]] = z[f"{mode}_te_X"]
    assert np.isfinite(Ftr).all() and np.isfinite(Ate).all(), "a row got no columns"
    out = os.environ["OUT"]
    np.savez(out, Ftr=Ftr, Ate=Ate, names=np.array(NAMES), Rtr=Rtr, Rte=Rte, mode=mode)
    say(f"J40D_OK {mode}: {out} train {Ftr.shape} test {Ate.shape}")


if STEP == "cut":
    cut(int(os.environ["DAY"]))
else:
    assemble(os.environ["MODE"])
