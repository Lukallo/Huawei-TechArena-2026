#!/usr/bin/env python3
"""box6 R121 engagement-state screen (Marsellus 23:48).

Per user, a bounded state at the cut: e0 = min(n_warm_clicks * d_click, e_max); then over train events < cut in time
order e += d_click on a click, -= d_skip on a no-click, clipped [0, e_max].  Features: e_hat, clip indicator, e_recent
(sum over the last 24 h before the cut, clipped).  Grid d_click {0.5,1,2,3,5} x d_skip {.02,.05,.1,.2}; screen on
event has-click AUC of P4 event mean + g*state on users with < 20 train events.  Kill if best improvement < 0.003.
If it passes, write the val columns and let the P4 staircase gate decide.

  .venv/bin/python box/box6_r121.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

T0, C4 = 1737331200, 1737676800
EMAX = 5.0
T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]
o = np.argsort(T["r_ev"], kind="stable"); Y = T["r_click"][o].reshape(-1, 10).astype(bool)
ev_ids = T["r_ev"][o][::10]; ev_click = Y.any(1).astype(np.float64)
ev_user = T["e_user"][ev_ids].astype(np.int64); ev_ts = T["e_ts"][ev_ids].astype(np.int64)
n_ev = len(ev_ids)
# warm-up clicks per user (unique history entries with ts < T0)
hl = np.diff(T["h_off"]); hu = np.repeat(T["e_user"].astype(np.int64), hl); hts = T["h_ts"]
m = hts < T0
key = np.unique(np.c_[hu[m], T["h_item"][m].astype(np.int64), hts[m]], axis=0)
warm = np.bincount(key[:, 0].astype(np.int64), minlength=54456)
# per-user event slices (all train events)
order = np.lexsort((ev_ts, ev_user)); su, st, sc = ev_user[order], ev_ts[order], ev_click[order]
uniq, starts = np.unique(su, return_index=True); ends = np.r_[starts[1:], len(su)]
# val events
val_ev = np.unique(T["r_ev"][vri]); pos = pd.Series(np.arange(n_ev), index=ev_ids); ve = pos.loc[val_ev].values.astype(int)
vu = T["e_user"][val_ev].astype(np.int64); vt = T["e_ts"][val_ev].astype(np.int64); vy = ev_click[ve]
cnt_user = np.bincount(ev_user, minlength=54456)
short = cnt_user[vu] < 20
base = np.load("../box6_dl/r89/box2_PROBE_P4_va.npy")
evbase = np.bincount(pd.Series(np.arange(len(val_ev)), index=val_ev).loc[T["r_ev"][vri]].values.astype(int),
                     weights=base) / 10.0
print(f"val events {len(val_ev):,}, short-history {short.sum():,} ({short.mean():.3f}), base short AUC {roc_auc_score(vy[short], evbase[short]):.4f}")
GRID_DC = [0.5, 1, 2, 3, 5]; GRID_DS = [0.02, 0.05, 0.1, 0.2]
rows = []
for dc in GRID_DC:
    for ds in GRID_DS:
        state = np.empty(54456); recent = np.empty(54456)
        for u, a, b in zip(uniq, starts, ends):
            times, clicks = st[a:b], sc[a:b]
            e = min(warm[int(u)] * dc, EMAX)
            for t, c in zip(times, clicks):
                e = min(EMAX, max(0.0, e + (dc if c else -ds)))
            state[int(u)] = e
            w = times >= C4 - 86400
            recent[int(u)] = min(EMAX, max(0.0, (dc * clicks[w] - ds * (~clicks[w].astype(bool))).sum()))
        sv, rv = state[vu], recent[vu]
        clip = ((sv <= 1e-9) | (sv >= EMAX - 1e-9)).astype(float)
        best = (-1, 0)
        for g in np.r_[0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2]:
            for x in (sv, -sv, rv, -rv, clip, -clip):
                a = roc_auc_score(vy[short], evbase[short] + g * x[short])
                if a > best[0]:
                    best = (a, g)
        rows.append(dict(dc=dc, ds=ds, auc=best[0], g=best[1], improve=best[0] - roc_auc_score(vy[short], evbase[short])))
df = pd.DataFrame(rows).sort_values("improve", ascending=False)
print(df.head(10).to_string(index=False, formatters={"auc": "{:.5f}".format, "improve": "{:+.5f}".format}))
print("R121_DONE")
