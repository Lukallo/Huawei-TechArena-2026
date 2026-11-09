#!/usr/bin/env python3
"""osprey (box6) R9: long-delay anatomy. Why are val events >= 24 h after C4 harder within-slate? Clicked val events split by delay
(< 24 h vs >= 24 h). Per group: within-slate AUC of combo10 (and of a fixed-geometry clicks-only taste solve, osprey_warmw arm 1.0)
and the composition of the factors the laptop listed:
 (a) candidate cold-start: pre-C4 click count of the clicked item and of the slate's candidates (0 / 1-5 / 6-20 / 21+)
 (b) user activity: pre-C4 clicks of the user (0 / 1-4 / 5-9 / 10-19 / 20+) and pre-C4 events
 (c) slate composition: mean candidate log pre-C4 impressions, share of never-shown-before candidates
Then direct standardisation: the >= 24 h group's AUC re-weighted to the < 24 h group's mix of each factor (and of all three jointly),
to say how much of the gap each factor explains.
  BASE=../box6_dl/c10/x/combo10_va.npy python box/osprey_delay.py
"""
import os

import numpy as np
import pandas as pd

T0, C4, NU, NI = 1737331200, 1737676800, 54456, 50000
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; vu = r_user[vri].astype(np.int64); vi = r_item[vri].astype(np.int64)
pre = (e_ts < C4)[r_ev]
hu = np.r_[np.repeat(e_user, np.diff(h_off)), np.repeat(E["e_user"], np.diff(E["h_off"]))]
hi = np.r_[h_item, E["h_item"]]; ht = np.r_[h_ts, E["h_ts"]]; hk = ht < C4; ck = pre & (r_click == 1)
cl = pd.DataFrame({"u": np.r_[hu[hk], r_user[ck]], "i": np.r_[hi[hk], r_item[ck]], "t": np.r_[ht[hk], e_ts[r_ev[ck]]]}).drop_duplicates()
n_clk_i = np.bincount(cl.i.values.astype(np.int64), minlength=NI); n_clk_u = np.bincount(cl.u.values.astype(np.int64), minlength=NU)
n_imp_i = np.bincount(r_item[pre].astype(np.int64), minlength=NI)
n_ev_u = np.bincount(e_user[e_ts < C4].astype(np.int64), minlength=NU)

Y = y.reshape(-1, 10); clicked = Y.sum(1) == 1
ets = e_ts[ev].reshape(-1, 10)[:, 0]; ue = vu.reshape(-1, 10)[:, 0]; It = vi.reshape(-1, 10)
dl = (ets - C4) / 3600.0; long_ = dl >= 24
pos_i = It[np.arange(len(It)), Y.argmax(1)]


def bucket(x, edges):
    return np.digitize(x, edges)


F = pd.DataFrame({
    "long": long_, "clicked": clicked,
    "pos_cold": bucket(n_clk_i[pos_i], [1, 6, 21]),                      # clicked item: 0 / 1-5 / 6-20 / 21+ pre-C4 clicks
    "slate_cold": bucket((n_clk_i[It] == 0).sum(1), [1, 2, 4]),          # number of zero-click candidates: 0 / 1 / 2-3 / 4+
    "uact": bucket(n_clk_u[ue], [1, 5, 10, 20]),                         # user pre-C4 clicks: 0 / 1-4 / 5-9 / 10-19 / 20+
    "uev": bucket(n_ev_u[ue], [1, 3, 6]),                                # user pre-C4 events: 0 / 1-2 / 3-5 / 6+
    "slate_pop": bucket(np.log1p(n_imp_i[It]).mean(1), [2.5, 3.0, 3.5]),
    "new_cands": bucket((n_imp_i[It] == 0).sum(1), [1, 3]),              # never-shown-before candidates: 0 / 1-2 / 3+
})


def per_event_wauc(s_):
    S_ = np.asarray(s_).reshape(-1, 10); ps = (S_ * Y).sum(1, keepdims=True)
    return ((S_ < ps).sum(1) + 0.5 * ((S_ == ps).sum(1) - 1)) / 9.0          # only meaningful for clicked events


base = np.load(os.environ.get("BASE", "../box6_dl/c10/x/combo10_va.npy")); F["w_c10"] = per_event_wauc(base)
C = F[F.clicked].copy()
print(f"clicked val events {len(C):,}: < 24 h {int((~C.long).sum()):,}, >= 24 h {int(C.long.sum()):,} (delay share of clicked events {C.long.mean():.3f})")
print(f"combo10 within-slate: < 24 h {C[~C.long].w_c10.mean():.4f}, >= 24 h {C[C.long].w_c10.mean():.4f}, gap {C[C.long].w_c10.mean() - C[~C.long].w_c10.mean():+.4f}")
gap = C[C.long].w_c10.mean() - C[~C.long].w_c10.mean()
for f in ("pos_cold", "slate_cold", "uact", "uev", "slate_pop", "new_cands"):
    tab = C.groupby([f, "long"]).w_c10.agg(["mean", "count"]).unstack("long")
    sh_s = tab["count"][False] / tab["count"][False].sum(); sh_l = tab["count"][True] / tab["count"][True].sum()
    std = float((tab["mean"][True] * sh_s).sum())                         # long group at the short group's mix of f
    print(f"\n[{f}]  share <24h / >=24h and AUC <24h / >=24h per level")
    for lv in tab.index:
        print(f"   {lv}: share {sh_s.get(lv, 0):.3f} / {sh_l.get(lv, 0):.3f}   AUC {tab['mean'][False].get(lv, np.nan):.4f} / {tab['mean'][True].get(lv, np.nan):.4f}")
    print(f"   >=24h standardised to the <24h mix of {f}: {std:.4f} -> explains {(std - C[C.long].w_c10.mean()) / -gap * 100:+.0f}% of the gap")
key = ["pos_cold", "uact", "slate_cold"]
g = C.groupby(key + ["long"]).w_c10.agg(["mean", "count"]).unstack("long").dropna()
ws = g["count"][False] / g["count"][False].sum(); std = float((g["mean"][True] * ws).sum() / ws.sum())
print(f"\njoint (pos_cold x uact x slate_cold, {len(g)} cells): >=24h standardised {std:.4f} -> explains {(std - C[C.long].w_c10.mean()) / -gap * 100:+.0f}% of the gap")
print("OSPREY_DELAY_DONE")
