#!/usr/bin/env python3
"""box1 R192 (pre-registered): time-local item exposure, label-free. r = log1p(n_win(i,t)) - log1p(n_pre(i)); n_win = impressions of item i in
the same side's slates with ts in [t-12h, t+12h] (val: train slates ts >= C4; d6: train ts >= C6; eval: eval.npz slates); n_pre = mean daily
impressions of i over the 3 days before the side's cut (train). Arms: A = r, B = r within-event demeaned. Out box/work/r192/r192_{A,B}_{va,d6,ev}.npy
(va = pool va_rowidx order, d6 = box5_d6_rows order, ev = POOL ev_rowid order + eval-order copy)."""
import hashlib, os
import numpy as np
T0, DAY, W = 1737331200, 86400, 12 * 3600; NI = 50000
T = np.load("data/train.npz"); E = np.load("data/eval.npz", allow_pickle=True); P = np.load("adx/pool_rg/pool_r6_rg.npz", allow_pickle=True)
rts = T["e_ts"][T["r_ev"]]; os.makedirs("box/work/r192", exist_ok=True); md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def col(cut, src_ts, src_item, tgt_ts, tgt_item):
    o = np.lexsort((src_ts, src_item)); si, st = src_item[o], src_ts[o]          # sorted by (item, ts)
    key = si.astype(np.int64) * 10**10 + st; q = tgt_item.astype(np.int64) * 10**10
    n_win = np.searchsorted(key, q + tgt_ts + W, side="right") - np.searchsorted(key, q + tgt_ts - W, side="left")
    # AMENDED before any read (box1 20:3x): SHARES, not counts -> comparable across sides of different slate density
    ss = np.sort(src_ts); ev_win = (np.searchsorted(ss, tgt_ts + W, side="right") - np.searchsorted(ss, tgt_ts - W, side="left")) / 10.0   # side events in window
    pre = (rts >= cut - 3 * DAY) & (rts < cut); n_pre = np.bincount(T["r_item"][pre], minlength=NI); ev_pre = pre.sum() / 10.0
    r = np.log((n_win + 0.5) / np.maximum(ev_win, 1)) - np.log((n_pre[tgt_item] + 0.5) / ev_pre); rb = r - np.repeat(r.reshape(-1, 10).mean(1), 10)
    return r, rb, n_win
sides = {}
vr = P["va_rowidx"]; sides["va"] = (T0 + 4 * DAY, rts[vr], T["r_item"][vr], rts[vr], T["r_item"][vr])   # AMENDED: source = first-event (pool) slates, as eval
dr = np.load("box/work/walk/d6in/box5_d6_rows.npy").astype(np.int64); sides["d6"] = (T0 + 6 * DAY, rts[dr], T["r_item"][dr], rts[dr], T["r_item"][dr])   # AMENDED: d6 first-event slates
pos = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}; perm = np.array([pos[r] for r in P["ev_rowid"].astype(str)]); ets = E["e_ts"][E["r_ev"]]
sides["ev"] = (T0 + 7 * DAY, ets, E["r_item"], ets[perm], E["r_item"][perm])
for s, (cut, a, b, c, d) in sides.items():
    r, rb, nw = col(cut, a, b, c, d)
    for arm, x in (("A", r), ("B", rb)):
        f = f"box/work/r192/r192_{arm}_{s}.npy"; np.save(f, x.astype(np.float32)); extra = ""
        if s == "ev": fe = f.replace("_ev.npy", "_ev_evalorder.npy"); np.save(fe, x[np.argsort(perm)].astype(np.float32)); extra = f" eval-order {md5(fe)}"
        print(f"{s} {arm}: n {len(x):,} mean {x.mean():+.3f} sd {x.std():.3f} | n_win median {np.median(nw):.0f} | md5 {md5(f)}{extra}", flush=True)
