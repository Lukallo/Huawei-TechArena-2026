#!/usr/bin/env python3
"""box6 R121 build: engagement-state columns at the C4/C7 cut (best screen grid dc=2.0, ds=0.2, e_max=5)."""
import numpy as np
import pandas as pd

T0, C4, C7 = 1737331200, 1737676800, 1737936000
DC, DS, EMAX = 2.0, 0.2, 5.0
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
o = np.argsort(T["r_ev"], kind="stable"); Y = T["r_click"][o].reshape(-1, 10).astype(bool)
ev_ids = T["r_ev"][o][::10]; ev_click = Y.any(1).astype(np.float64)
ev_user = T["e_user"][ev_ids].astype(np.int64); ev_ts = T["e_ts"][ev_ids].astype(np.int64)
hl = np.diff(T["h_off"]); hu = np.repeat(T["e_user"].astype(np.int64), hl)
m = T["h_ts"] < T0; key = np.unique(np.c_[hu[m], T["h_item"][m].astype(np.int64), T["h_ts"][m]], axis=0)
warm = np.bincount(key[:, 0].astype(np.int64), minlength=54456)
order = np.lexsort((ev_ts, ev_user)); su, st, sc = ev_user[order], ev_ts[order], ev_click[order]
uniq, starts = np.unique(su, return_index=True); ends = np.r_[starts[1:], len(su)]


def build(cut):
    state = np.zeros(54456); recent = np.zeros(54456)
    for u, a, b in zip(uniq, starts, ends):
        e = min(warm[int(u)] * DC, EMAX)
        for t, c in zip(st[a:b], sc[a:b]):
            if t >= cut:
                break
            e = min(EMAX, max(0.0, e + (DC if c else -DS)))
        state[int(u)] = e
        times = st[a:b]; clicks = sc[a:b]
        w = (times >= cut - 86400) & (times < cut)
        recent[int(u)] = min(EMAX, max(0.0, (DC * clicks[w] - DS * (~clicks[w].astype(bool))).sum()))
    clip = ((state <= 1e-9) | (state >= EMAX - 1e-9)).astype(np.float64)
    return state, recent, clip


def map_rows(users, state, recent, clip):
    u = users.astype(np.int64)
    return state[u], recent[u], clip[u]

# val rows: user of each row's event
vri = Z["va_rowidx"]; ev_of = T["r_ev"][vri]
vu = T["e_user"][ev_of].astype(np.int64)
sv, rv, cv = map_rows(vu, *build(C4))
np.save("../box6_dl/r89/box6_r121_state_va.npy", sv.astype(np.float32))
np.save("../box6_dl/r89/box6_r121_neg_va.npy", (-sv).astype(np.float32))
np.save("../box6_dl/r89/box6_r121_recent_va.npy", rv.astype(np.float32))
np.save("../box6_dl/r89/box6_r121_clip_va.npy", cv.astype(np.float32))
# eval rows: user of each row (all rows of an event share user)
eu = E["e_user"].astype(np.int64)
se, re, ce = map_rows(eu, *build(C7))
np.save("../box6_dl/r89/box6_r121_state_ev.npy", se.astype(np.float32))
np.save("../box6_dl/r89/box6_r121_recent_ev.npy", re.astype(np.float32))
np.save("../box6_dl/r89/box6_r121_clip_ev.npy", ce.astype(np.float32))
np.save("../box6_dl/r89/box6_r121_Rev.npy", np.arange(len(eu), dtype=np.int64))
# quick read
y = Z["y_va"].astype(int); yev = np.bincount(pd.Series(np.arange(len(np.unique(ev_of))), index=np.unique(ev_of)).loc[ev_of].values.astype(int), weights=y) > 0
print("val state: mean %.3f q10 %.2f q50 %.2f q90 %.2f clip %.3f recent mean %.3f" % (sv.mean(), np.quantile(sv, .1), np.quantile(sv, .5), np.quantile(sv, .9), cv.mean(), rv.mean()))
print("eval state: mean %.3f clip %.3f recent mean %.3f" % (se.mean(), ce.mean(), re.mean()))
