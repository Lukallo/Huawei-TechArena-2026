#!/usr/bin/env python3
"""box1 R138 'satisfaction' no-click shift (Marsellus 00:45, Lee / RecSim NG). P4 scores exist only on val rows, so the slate score is
the label-free taste proxy t = cos(Rocchio user (clicks < C4, R25 c4 items), item): column_e = max_j t over this val slate − max_j t over
the user's PREVIOUS event's slate (the user's latest event < C4; 0 if none). Staircase: the event column residualised (OLS over events)
on the f24 / R102 / r95 event means; written as a row column (same value on the event's 10 rows) for box1_offset_probe.py DEMEAN=2.
  python box/box1_r138_satis.py   -> box/work/r138_va.npy (+ the raw, non-residualised r138raw_va.npy)
"""
import numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
C4 = 1737676800; W = "box/work/combo13"
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; n = len(y); E = n // 10
T = np.load("data/train.npz"); r_ev, r_u, r_i, r_c, ets, eu = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"], T["e_user"].astype(np.int64)
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
V = unit(np.load("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64)); pre = ets[r_ev] < C4
hu = np.repeat(T["e_user"], np.diff(T["h_off"])).astype(np.int64); hk = T["h_ts"] < C4
cu = np.r_[hu[hk], r_u[pre & (r_c == 1)]]; ci = np.r_[T["h_item"][hk].astype(np.int64), r_i[pre & (r_c == 1)]]
NU = int(max(cu.max(), r_u.max(), eu.max())) + 1; Us = np.zeros((NU, 8)); np.add.at(Us, cu, V[ci]); U = unit(Us)
o = np.argsort(r_ev, kind="stable"); slate = r_i[o].reshape(-1, 10)          # slate items per event index
smax = lambda ev, u: (U[u][:, None, :] * V[slate[ev]]).sum(2).max(1)
vev = r_ev[vri].reshape(-1, 10)[:, 0]; vu = eu[vev]
cur = smax(vev, vu)
# each val user's latest event < C4
prev_ev = np.full(NU, -1, np.int64); pe = np.flatnonzero(ets < C4); oo = np.argsort(ets[pe], kind="stable"); prev_ev[eu[pe][oo]] = pe[oo]
pv = prev_ev[vu]; has = pv >= 0
prv = np.zeros(E); prv[has] = smax(pv[has], vu[has])
col = np.where(has, cur - prv, 0.0)
print(f"val events {E:,}, with a previous event < C4 {has.mean():.3f}; column mean {col.mean():+.4f} sd {col.std():.4f}")
zst = lambda v: (lambda q: (q - q.mean()) / q.std())(ndtri(rankdata(v) / (len(v) + 1)))
def load(path, rows=None):
    v = np.load(path).ravel().astype(float)
    if rows is None: return v
    r = np.load(rows); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    out = np.where(np.isnan(pos), np.nan, v[np.nan_to_num(pos, nan=0).astype(int)]); return np.where(np.isnan(out), np.nanmedian(out), out)
em = lambda v: v.reshape(-1, 10).mean(1)
X = np.c_[np.ones(E), em(load(f"{W}/fm_f24_va.npy")), em(load(f"{W}/box3_r102_va.npy")), em(zst(load(f"{W}/box5_r95clogit_va.npy", f"{W}/box5_r95clogit_Rva.npy")))]
beta = np.linalg.lstsq(X, col, rcond=None)[0]; res = col - X @ beta
r2 = 1 - res.var() / col.var(); hc = y.reshape(-1, 10).max(1)
print(f"staircase R^2 on (f24, R102, r95) event means {r2:.3f}; corr(raw col, has-click) {np.corrcoef(col, hc)[0, 1]:+.4f}, corr(residual, has-click) {np.corrcoef(res, hc)[0, 1]:+.4f}")
np.save("box/work/r138raw_va.npy", np.repeat(col, 10).astype(np.float32)); np.save("box/work/r138_va.npy", np.repeat(res, 10).astype(np.float32))
