#!/usr/bin/env python3
"""box6 R120: last-event has-click (and time since it) as event-level columns for the P4 offset gate.

For every scored event (pool val events and eval events): the user's previous *train* event with ts strictly before the
scored event; prev_click = whether that event had a click; dt_h = hours since it (capped 168; 168 if none).  Event-level
columns are broadcast to all 10 rows of the event.  No scored label is used: only events with ts < the scored event.
  .venv/bin/python box/box6_r120.py
"""
import numpy as np
import pandas as pd

Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
eu, ets = T["e_user"].astype(np.int64), T["e_ts"].astype(np.int64)
ev_of = T["r_ev"][vri]
# train event table: one row per event, click = any of its 10 rows
o = np.argsort(T["r_ev"], kind="stable"); Y = T["r_click"][o].reshape(-1, 10).astype(bool)
ev_ids = T["r_ev"][o][::10]; ev_click = Y.any(1)
ev_user = T["e_user"][ev_ids].astype(np.int64); ev_ts = T["e_ts"][ev_ids].astype(np.int64)
assert len(ev_user) == len(ev_ts) == len(ev_click)
order = np.lexsort((ev_ts, ev_user)); su, st, sc = ev_user[order], ev_ts[order], ev_click[order]
uniq, starts = np.unique(su, return_index=True); ends = np.r_[starts[1:], len(su)]
# map user -> slice
u_to_slice = {int(u): (int(a), int(b)) for u, a, b in zip(uniq, starts, ends)}


def prev_cols(users, times):
    pc = np.zeros(len(users), np.float64); dt = np.full(len(users), 168.0, np.float64)
    for i, (u, t) in enumerate(zip(users, times)):
        sl = u_to_slice.get(int(u))
        if sl is None:
            continue
        a, b = sl; j = int(np.searchsorted(st[a:b], int(t), side="left")) - 1
        if j >= 0:
            pc[i] = 1.0 if sc[a + j] else 0.0
            dt[i] = min((int(t) - int(st[a + j])) / 3600.0, 168.0)
    return pc, dt


# pool val events (unique)
val_ev = np.unique(ev_of)
pos = pd.Series(np.arange(len(ev_ids)), index=ev_ids)
ve = pos.loc[val_ev].values.astype(int); vu = T["e_user"][val_ev].astype(np.int64); vt = T["e_ts"][val_ev].astype(np.int64)
vpc, vdt = prev_cols(vu, vt)
# broadcast to rows
row_ev_pos = pd.Series(np.arange(len(val_ev)), index=val_ev)
ri = row_ev_pos.loc[ev_of].values.astype(int)
prev_va, dt_va = vpc[ri], vdt[ri]
np.save("../box6_dl/r89/box6_r120_prev_va.npy", prev_va.astype(np.float32))
np.save("../box6_dl/r89/box6_r120_dt_va.npy", dt_va.astype(np.float32))

# eval events
eev = E["r_ev"]; euid = E["e_user"].astype(np.int64); ets_e = E["e_ts"].astype(np.int64)
# one row per eval event
eo = np.argsort(eev, kind="stable"); e_ids = eev[eo][::10]; e_u = E["e_user"][e_ids].astype(np.int64); e_t = E["e_ts"][e_ids].astype(np.int64)
epc, edt = prev_cols(e_u, e_t)
epos = pd.Series(np.arange(len(e_ids)), index=e_ids); eri = epos.loc[eev].values.astype(int)
np.save("../box6_dl/r89/box6_r120_prev_ev.npy", epc[eri].astype(np.float32))
np.save("../box6_dl/r89/box6_r120_dt_ev.npy", edt[eri].astype(np.float32))
np.save("../box6_dl/r89/box6_r120_Rev.npy", np.arange(len(eev), dtype=np.int64))
print(f"val rows {len(prev_va):,} events {len(val_ev):,} prev-click rate {vpc.mean():.3f} dt median {np.median(vdt):.2f}h")
print(f"eval rows {len(epc):,} events {len(e_ids):,} prev-click rate {epc.mean():.3f} dt median {np.median(edt):.2f}h")
