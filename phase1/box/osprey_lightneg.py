#!/usr/bin/env python3
"""osprey (box6) p7: box3's R3 suggestion. Light users' own impressions as weak negatives inside a PER-USER taste solve, with the
item vectors FIXED to the production sphere-8 geometry (box6 K24 sphfit at C4). Closed-form ridge per user (8x8):
  u = (sum_clicks v v' + WS sum_skips v v' + LAM I)^-1 (sum_clicks v - WS*A sum_skips v),   score = v_i . u
Pre-C4 only: clicks = histories + clicked train rows < C4 (deduped, as box3_g6); skips = shown-not-clicked train rows < C4.
Grid over WS (0 = clicks-only control), A, LAM. Metric: within-slate AUC on clicked val events with h_len 1-4 (the R3 segment),
also h_len 5-9 and all; vs combo10 on the same events. Bar (box3): +0.002 in-cohort over combo10's within, then +0.00010 residual.
  BASE=../box6_dl/c10/x/combo10_va.npy python box/osprey_lightneg.py
"""
import os
import time

import numpy as np
import pandas as pd

t0 = time.time(); C4 = 1737676800; NU, NI = 54456, 50000
say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; vu = r_user[vri].astype(np.int64); vi = r_item[vri].astype(np.int64)
pre = (e_ts < C4)[r_ev]
hu = np.r_[np.repeat(e_user, np.diff(h_off)), np.repeat(E["e_user"], np.diff(E["h_off"]))]
hi = np.r_[h_item, E["h_item"]]; ht = np.r_[h_ts, E["h_ts"]]; hk = ht < C4; ck = pre & (r_click == 1)
cl = pd.DataFrame({"u": np.r_[hu[hk], r_user[ck]], "i": np.r_[hi[hk], r_item[ck]], "t": np.r_[ht[hk], e_ts[r_ev[ck]]]}).drop_duplicates()
cu, ci = cl.u.values.astype(np.int64), cl.i.values.astype(np.int64)
sk = pre & (r_click == 0); su, si = r_user[sk].astype(np.int64), r_item[sk].astype(np.int64)
assert ht[hk].max() < C4 and e_ts[r_ev[sk]].max() < C4
V = np.load(os.environ.get("V", "box/work/k24/sphfit_c1737676800_k24_lw.npy")).astype(np.float64); K = V.shape[1]


def outer_sum(users, items, w=None):
    M = np.zeros((NU, K, K)); b = np.zeros((NU, K)); vv = V[items]
    ww = np.ones(len(users)) if w is None else w
    np.add.at(M, users, (vv[:, :, None] * vv[:, None, :]) * ww[:, None, None]); np.add.at(b, users, vv * ww[:, None])
    return M, b


Mc, bc = outer_sum(cu, ci); Ms, bs = outer_sum(su, si); say(f"Gram blocks ready: clicks {len(cu):,}, skips {len(su):,}")
hlen = np.diff(h_off)[ev].reshape(-1, 10)[:, 0]
Y = y.reshape(-1, 10); clicked = Y.sum(1) == 1
cohorts = {"h1-4": (hlen >= 1) & (hlen <= 4), "h5-9": (hlen >= 5) & (hlen <= 9), "h0": hlen == 0, "all": np.ones(len(hlen), bool)}


def wauc(s_, m):
    S_ = np.asarray(s_).reshape(-1, 10); h = clicked & m; S_, Yv = S_[h], Y[h]
    ps = (S_ * Yv).sum(1, keepdims=True); return float(((S_ < ps).sum(1) + 0.5 * ((S_ == ps).sum(1) - 1)).mean() / 9)


base = np.load(os.environ.get("BASE", "../box6_dl/c10/x/combo10_va.npy"))
print("cohort sizes (clicked events): " + ", ".join(f"{k} {int((clicked & m).sum()):,}" for k, m in cohorts.items()))
print("combo10      " + "  ".join(f"{k} {wauc(base, m):.4f}" for k, m in cohorts.items()), flush=True)
res = []
for LAM in (0.3, 1.0, 3.0):
    for WS, A in ((0.0, 0.0), (0.05, 1.0), (0.1, 0.3), (0.1, 1.0), (0.3, 0.3), (0.3, 1.0)):
        M = Mc + WS * Ms + LAM * np.eye(K)[None]; b = bc - WS * A * bs
        U = np.linalg.solve(M, b[:, :, None])[:, :, 0]
        s = (V[vi] * U[vu]).sum(1)
        r = {k: wauc(s, m) for k, m in cohorts.items()}; res.append((LAM, WS, A, r))
        print(f"LAM {LAM:<4g} WS {WS:<5g} A {A:<4g} " + "  ".join(f"{k} {v:.4f}" for k, v in r.items()), flush=True)
best = max(res, key=lambda t: t[3]["h1-4"]); ctl = max([t for t in res if t[1] == 0], key=lambda t: t[3]["h1-4"])
print(f"BEST h1-4: LAM {best[0]} WS {best[1]} A {best[2]}: {best[3]['h1-4']:.4f} vs clicks-only {ctl[3]['h1-4']:.4f} "
      f"(d {best[3]['h1-4'] - ctl[3]['h1-4']:+.4f}) vs combo10 {wauc(base, cohorts['h1-4']):.4f} (d {best[3]['h1-4'] - wauc(base, cohorts['h1-4']):+.4f})")
say("OSPREY_LIGHTNEG_DONE")
