#!/usr/bin/env python3
"""box1 INDEPENDENT build of R190 from box5's 18:55 pre-registration (user has-click residual carry-over, all labelled events).
side d6: scoring cut C6, residual window [C4, C6), prior from events < C4, targets = box5_d6_rows (dec258b6) order.
side ev: scoring cut C7, residual window [C5, C7), prior from events < C5, targets = eval rows in POOL ev_rowid order (+ eval-order copy).
p_u = (c_u + a) / (n_u + a + b), n_u / c_u = the user's events / has-click events before the window; (a, b) = Beta method of moments on the
per-user has-click rates of users with n_u >= 1 (unweighted)  [box1's reading of "MoM on those events"; declared].
R_u = sum_e w_e (hasclick_e - p_u) / (sum_e w_e + k), w_e = 2^(-(cut - t_e) / (h days)), e = the user's labelled events in the window.
Users without window events -> 0. Raw R (no z). Configs: (h 3, k 2) = registered; (1,2), (1,5), (3,5) record only."""
import hashlib, os
import numpy as np
T0, DAY = 1737331200, 86400; C4, C5, C6, C7 = (T0 + d * DAY for d in (4, 5, 6, 7))
T = np.load("data/train.npz"); E = np.load("data/eval.npz", allow_pickle=True); P = np.load("adx/pool_rg/pool_r6_rg.npz", allow_pickle=True)
NU = int(max(T["r_user"].max(), E["r_user"].max())) + 1
ets, eu = T["e_ts"], T["e_user"].astype(np.int64)
o = np.argsort(T["r_ev"], kind="stable"); hc = T["r_click"][o].reshape(-1, 10).max(1).astype(float)   # event has-click, event order
assert len(hc) == len(ets)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
OUT = "box/work/r190"; os.makedirs(OUT, exist_ok=True)
def column(cut, w0):
    pre = ets < w0; n = np.bincount(eu[pre], minlength=NU).astype(float); c = np.bincount(eu[pre], hc[pre], minlength=NU)
    r = c[n >= 1] / n[n >= 1]; m, v = r.mean(), r.var(); s = m * (1 - m) / v - 1; a, b = m * s, (1 - m) * s
    p = (c + a) / (n + a + b)
    win = (ets >= w0) & (ets < cut); u = eu[win]; t = ets[win]; y = hc[win]
    out = {}
    for h in (1, 3):
        w = 2.0 ** (-(cut - t) / (h * DAY)); num = np.bincount(u, w * (y - p[u]), minlength=NU); den = np.bincount(u, w, minlength=NU)
        for k in (2, 5): out[(h, k)] = num / (den + k)
    print(f"cut {cut}: prior events {pre.sum():,} (a {a:.3f} b {b:.3f}, pop rate {m:.4f}), window events {win.sum():,} over {len(np.unique(u)):,} users", flush=True)
    return out
for side in ("d6", "ev"):
    if side == "d6":
        cols = column(C6, C4); rows = np.load("box/work/walk/d6in/box5_d6_rows.npy").astype(np.int64); assert md5("box/work/walk/d6in/box5_d6_rows.npy") == "dec258b6"
        tu = T["r_user"][rows].astype(np.int64)
        assert ets[T["r_ev"][rows]].min() >= C6
    else:
        cols = column(C7, C5); pos = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}; perm = np.array([pos[r] for r in P["ev_rowid"].astype(str)])
        tu = E["r_user"][perm].astype(np.int64); inv = np.argsort(perm)   # eval-order copy: x_eval = x_pool[inv]
    for (h, k), R in cols.items():
        x = R[tu].astype(np.float32); f = f"{OUT}/box1_r190_h{h}k{k}_{side}.npy"; np.save(f, x)
        extra = ""
        if side == "ev":
            fe = f.replace("_ev.npy", "_ev_evalorder.npy"); np.save(fe, x[inv]); extra = f" | eval-order {md5(fe)}"
        print(f"{side} h{h} k{k}: nonzero {(x != 0).mean():.4f} sd {x.std():.4f} mean {x.mean():+.5f} md5 {md5(f)}{extra}" + ("   <- REGISTERED" if (h, k) == (3, 2) else ""), flush=True)
