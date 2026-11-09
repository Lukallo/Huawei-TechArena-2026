#!/usr/bin/env python3
"""osprey R7 follow-up: warm-up history clicks (h_ts < train start) predict taste ~6-7% worse than in-window clicks at EVERY age (no
drift inside either group), so test down-weighting them in a per-user taste solve (fixed sphere-8 items, clicks-only ridge LAM 3,
as osprey_lightneg.py's best). Within-slate AUC on clicked val events: all, delay >= 24 h after C4, light users h1-4.
"""
import numpy as np, pandas as pd
T0, C4, NU, NI = 1737331200, 1737676800, 54456, 50000
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; vu = r_user[vri].astype(np.int64); vi = r_item[vri].astype(np.int64)
pre = (e_ts < C4)[r_ev]
hu = np.r_[np.repeat(e_user, np.diff(h_off)), np.repeat(E["e_user"], np.diff(E["h_off"]))]
hi = np.r_[h_item, E["h_item"]]; ht = np.r_[h_ts, E["h_ts"]]; hk = ht < C4; ck = pre & (r_click == 1)
cl = pd.DataFrame({"u": np.r_[hu[hk], r_user[ck]], "i": np.r_[hi[hk], r_item[ck]], "t": np.r_[ht[hk], e_ts[r_ev[ck]]]}).drop_duplicates()
cu, ci, warm = cl.u.values.astype(np.int64), cl.i.values.astype(np.int64), cl.t.values < T0
V = np.load("box/work/k24/sphfit_c1737676800_k24_lw.npy").astype(np.float64); K = V.shape[1]; vv = V[ci]
Y = y.reshape(-1, 10); clicked = Y.sum(1) == 1
ets = e_ts[ev].reshape(-1, 10)[:, 0]; hlen = np.diff(h_off)[ev].reshape(-1, 10)[:, 0]
coh = {"all": np.ones(len(ets), bool), "delay>=24h": ets - C4 >= 86400, "h1-4": (hlen >= 1) & (hlen <= 4)}
def wauc(s_, m):
    S_ = np.asarray(s_).reshape(-1, 10); h = clicked & m; S_, Yv = S_[h], Y[h]
    ps = (S_ * Yv).sum(1, keepdims=True); return float(((S_ < ps).sum(1) + 0.5 * ((S_ == ps).sum(1) - 1)).mean() / 9)
print(f"clicks {len(cu):,}, warm-up share {warm.mean():.3f}; cohorts " + ", ".join(f"{k} {int((clicked & m).sum()):,}" for k, m in coh.items()))
for ww in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
    w = np.where(warm, ww, 1.0); M = np.zeros((NU, K, K)); b = np.zeros((NU, K))
    np.add.at(M, cu, (vv[:, :, None] * vv[:, None, :]) * w[:, None, None]); np.add.at(b, cu, vv * w[:, None])
    U = np.linalg.solve(M + 3.0 * np.eye(K)[None], b[:, :, None])[:, :, 0]; s = (V[vi] * U[vu]).sum(1)
    print(f"warm weight {ww:<4g} " + "  ".join(f"{k} {wauc(s, m):.4f}" for k, m in coh.items()), flush=True)
