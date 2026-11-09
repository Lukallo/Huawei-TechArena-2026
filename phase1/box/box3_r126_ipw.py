#!/usr/bin/env python3
"""R126 (box3, 'Team C'): inverse-propensity-weighted history clicks inside the taste (Rocchio) estimator.
Propensity e(item | time bucket, user-activity bin) from SLATE FREQUENCY only (no taste): share of the item among all impressions of
events < cut in that (tb, act) cell (+ a small pseudo-count), normalised by its mean so 1/e is relative; weight w = min(1 / e, 10).
User taste u = unit(sum_clicks w * v_item) over clicks < cut (slate clicks of events < cut + history clicks h_ts < cut, deduped
(user, item, minute)); tb = hour // 6 (as e_tb), act bin = quartile of the user's event count < cut. Item vectors V = R25 K24 at the cut
(unit). Score = cos(u, v_cand); ARM=plain gives the unweighted Rocchio control. Output std over rows, pool va_rowidx (val) / eval.npz
row order (final).  MODE=val|final ARM=ipw|plain VFILE=<R25 K24 at the cut> OUT=<npy> python box/box3_r126_ipw.py
"""
import os

import numpy as np

T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000
MODE = os.environ.get("MODE", "val"); ARM = os.environ.get("ARM", "ipw"); CUT = T0 + (4 if MODE == "val" else 7) * DAY
T = np.load("data/train.npz"); r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
e_ts, e_user, h_off, h_item, h_ts = T["e_ts"], T["e_user"].astype(np.int64), T["h_off"], T["h_item"].astype(np.int64), T["h_ts"]
V = np.load(os.environ["VFILE"]).astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
tb = lambda ts: ((np.asarray(ts) % DAY) // 3600) // 6
pre_ev = e_ts < CUT
nev = np.bincount(e_user[pre_ev], minlength=NU); qs = np.quantile(nev[nev > 0], [0.25, 0.5, 0.75]); act = np.searchsorted(qs, nev, side="right")
# propensity table from impressions of events < cut: cell = tb * 4 + act
pre_row = pre_ev[r_ev]; cell = (tb(e_ts[r_ev[pre_row]]) * 4 + act[r_user[pre_row]]).astype(np.int64)
cnt = np.zeros((16, NI)); np.add.at(cnt, (cell, r_item[pre_row]), 1.0)
prop = (cnt + 0.5) / (cnt.sum(1, keepdims=True) + 0.5 * NI); prop = prop / prop.mean(1, keepdims=True)   # relative: mean 1 per cell
# clicks < cut: slate clicks + history clicks, deduped by (user, item, minute)
sc = pre_row & (r_click == 1)
hu = np.repeat(e_user, np.diff(h_off)); hk = h_ts < CUT
U_ = np.r_[r_user[sc], hu[hk]]; I_ = np.r_[r_item[sc], h_item[hk]]; S_ = np.r_[e_ts[r_ev[sc]], h_ts[hk]]
key = np.unique((U_ * NI + I_) * (1 << 22) + (S_ - T0 + 30 * DAY) // 60)
cu = key // (NI * (1 << 22)); ci = (key // (1 << 22)) % NI; cts = (key % (1 << 22)) * 60 + T0 - 30 * DAY
w = np.minimum(1.0 / prop[tb(cts) * 4 + act[cu], ci], 10.0) if ARM == "ipw" else np.ones(len(cu))
Uv = np.zeros((NU, V.shape[1])); np.add.at(Uv, cu, w[:, None] * V[ci]); Uv /= np.linalg.norm(Uv, axis=1, keepdims=True) + 1e-12
print(f"{MODE} {ARM}: clicks {len(cu):,}, weight q01/50/99 {np.round(np.percentile(w, [1, 50, 99]), 3)}, clipped {np.mean(w >= 10):.4f}", flush=True)
if MODE == "val":
    ri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]; uu, ii = r_user[ri], r_item[ri]
else:
    E = np.load("data/eval.npz"); uu, ii = E["r_user"].astype(np.int64), E["r_item"].astype(np.int64)
s = (Uv[uu] * V[ii]).sum(1); s = (s - s.mean()) / s.std()
np.save(os.environ["OUT"], s.astype(np.float32)); print(f"wrote {os.environ['OUT']} ({len(s):,} rows)")
