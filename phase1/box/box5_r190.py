#!/usr/bin/env python3
"""R190 (box5, pre-registered 18:5x): user residual carry-over from ALL labelled events in a 2-day window before the scoring cut.
Base (declared proxy, P5 only scores the pool rows): the user's event has-click prior from events BEFORE the window, beta-binomial (MoM)
shrunk: p_u. Column R_u = sum_e w_e (hasclick_e - p_u) / (sum_e w_e + k), w_e = 2^(-(cut - t_e)/h days); users without window events -> 0.
d6 test: window [C4, C6), prior < C4, rows = box5_d6_rows. eval: window [C5, C7), prior < C5, rows = pool ev_rowid order. FIXED h 3, k 2, g -0.010.
Reads on box5's B+L22 d6 chain (fresh events): (a) R190 REPLACING C2 in B+L22+C2 [PRIMARY], (b) R190 on B+L22, (c) R190 on top of B+L22+C2.
"""
import numpy as np, hashlib
from sklearn.metrics import roc_auc_score as AUC

T0, DAY = 1737331200, 86400; C4, C5, C6, C7 = (T0 + d * DAY for d in (4, 5, 6, 7))
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); PZ = np.load("adx/pool_rg/pool_r6_rg.npz")
o = np.argsort(T["r_ev"], kind="stable"); hc = T["r_click"][o].reshape(-1, 10).max(1).astype(float)   # event has-click, event id order
ets, eu = T["e_ts"].astype(np.int64), T["e_user"].astype(np.int64); NU = int(max(eu.max(), E["r_user"].max())) + 1
def column(win_lo, cut, h, k):
    pri = ets < win_lo; n = np.bincount(eu[pri], minlength=NU).astype(float); c = np.bincount(eu[pri], weights=hc[pri], minlength=NU)
    m = n > 0; r = c[m] / n[m]; mu, var = r.mean(), r.var(); s = max(mu * (1 - mu) / max(var, 1e-9) - 1, 1.0); a, b = mu * s, (1 - mu) * s   # MoM (on users' rates)
    pu = (c + a) / (n + a + b)
    w_ = (ets >= win_lo) & (ets < cut); wt = 2.0 ** (-(cut - ets[w_]) / (h * DAY)); uu = eu[w_]
    num = np.bincount(uu, weights=wt * (hc[w_] - pu[uu]), minlength=NU); den = np.bincount(uu, weights=wt, minlength=NU)
    return num / (den + k), (den > 0)
def zself(v): return (v - v.mean()) / v.std()
d6rows = np.load("box/work/box5_r152/box5_d6_rows.npy"); y6 = np.load("box/work/box5_r152/box5_d6_y.npy").astype(int)
assert (ets[T["r_ev"][d6rows]] >= C6).all()
fresh = np.load("box/work/r187/box5_d6_fresh_mask.npy"); BLd = np.load("box/work/r187/box5_BL22_d6.npy").astype(np.float64)
C2d = np.load("../box5_dl/srs5/x/data/fable5_carry_d6.npy").astype(np.float64); BLC2 = BLd + 0.79 * (-0.010) * zself(C2d)
u6 = T["r_user"][d6rows].astype(np.int64)
def boot(a, b, yy, ev_idx, n=300, seed=1):
    rb = np.random.default_rng(seed); r10 = np.arange(10)
    bs = np.array([(lambda i: AUC(yy[i], a[i]) - AUC(yy[i], b[i]))((e[:, None] * 10 + r10).ravel()) for e in (ev_idx[rb.integers(0, len(ev_idx), len(ev_idx))] for _ in range(n))])
    return (bs > 0).mean(), np.percentile(bs, 10)
i6 = np.flatnonzero(fresh[::10]); dl = lambda a, b: AUC(y6[fresh], a[fresh]) - AUC(y6[fresh], b[fresh])
for h, k in ((3, 2), (1, 2), (3, 5), (1, 5)):
    Ru, has = column(C4, C6, h, k); col = Ru[u6]; z = zself(col); tag = "FIXED" if (h, k) == (3, 2) else "record"
    rid = lambda x: 0.79 * (-0.010) * x
    a_ = BLd + rid(z); c_ = BLC2 + rid(z)
    line = f"[{tag}] h {h} k {k}: d6 nonzero {(col != 0).mean():.3f}, corr with C2 {np.corrcoef(col, C2d)[0, 1]:+.3f} | (a) REPLACES C2: {dl(a_, BLC2):+.6f}"
    if tag == "FIXED":
        Pa, qa = boot(a_, BLC2, y6, i6); Pb, qb = boot(a_, BLd, y6, i6); Pc, qc = boot(c_, BLC2, y6, i6)
        line += f" (P {Pa:.3f} p10 {qa:+.6f}) | (b) on B+L22: {dl(a_, BLd):+.6f} (P {Pb:.3f}) | (c) on top of C2: {dl(c_, BLC2):+.6f} (P {Pc:.3f} p10 {qc:+.6f})"
        # eval column (window [C5, C7), prior < C5), pool ev_rowid order
        Re, _ = column(C5, C7, h, k); pos = {r: i for i, r in enumerate(E["r_rowid"])}; idx = np.array([pos[r] for r in PZ["ev_rowid"]])
        ce = Re[E["r_user"][idx].astype(np.int64)]; np.save("box/work/r187/box5_r190_ev_poolorder.npy", ce.astype(np.float32)); np.save("box/work/r187/box5_r190_d6.npy", col.astype(np.float32))
        line += f" | ev col nonzero {(ce != 0).mean():.3f} sd {ce.std():.4f} vs d6 sd {col.std():.4f}"
    else:
        line += f" | (b) on B+L22: {dl(a_, BLd):+.6f} | (c) on top of C2: {dl(c_, BLC2):+.6f}"
    print(line, flush=True)
