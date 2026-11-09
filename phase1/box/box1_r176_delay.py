#!/usr/bin/env python3
"""box1 R176 'delay offset' (pre-registered 14:2x UTC): event-level D = (clip(log1p(delay_h), 0, log1p(72)) - m_va) / s_va, delay_h = hours from
the side's cut (C4 va / C6 d6 / C7 ev) to the event, VAL constants on every side. ADD on P5, g per house train half on [-0.10, 0.05].
Legs: (a) val; (b) val weighted by vincent_delayw_va (0cdf0336); (c) val weighted by butch_actw4d_fine_va (bd621b61); (d) d6 ADD on probit(d6 base)
+ f24 / R102 / W6b (refit per half), primary = d6 events not in the C4 pool. PASS = all four > 0 AND val conf P >= 0.85. + per-activity table."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
L = lambda p: np.load(p).astype(float).ravel(); zs = lambda x: (x - x.mean()) / x.std(); pr = lambda v: ndtri(rankdata(v) / (len(v) + 1))
T = np.load("data/train.npz"); E_ = np.load("data/eval.npz"); T0, DAY = 1737331200, 86400; C4, C6, C7 = T0 + 4 * DAY, T0 + 6 * DAY, T0 + 7 * DAY
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]; yv = Z["y_va"].astype(int)
f = lambda dh: np.log1p(np.clip(dh, 0, 72))
dv = f((T["e_ts"][T["r_ev"][vri]] - C4) / 3600.0); m, s = dv.mean(), dv.std(); D = lambda x: (x - m) / s
Dv = D(dv); d6r = np.load("box/work/combo13/box5_d6_rows.npy").astype(np.int64); Dd = D(f((T["e_ts"][T["r_ev"][d6r]] - C6) / 3600.0))
Dev = D(f((E_["e_ts"][E_["r_ev"]] - C7) / 3600.0))
print(f"D val mean {Dv.mean():+.3f} sd {Dv.std():.3f} | d6 mean {Dd.mean():+.3f} sd {Dd.std():.3f} | ev mean {Dev.mean():+.3f} sd {Dev.std():.3f} (val constants, clipped at 72 h)", flush=True)
P5 = L("box/work/combo13/box2_PROBE_P5_va.npy"); WD = L("box/work/delay/vincent_delayw_va.npy"); WA = L("box/work/delay/butch_actw4d_fine_va.npy")
def wauc(y, sc, w):
    o = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o], return_inverse=True)
    wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
def halves(n):
    r = np.random.default_rng(0); E = n // 10; h = [np.repeat(r.random(E) < 0.5, 10) for _ in range(2)]; return [h[0], ~h[0], h[1], ~h[1]]
G = np.round(np.arange(-0.10, 0.0501, 0.005), 3); SV = halves(len(yv)); gs = []; legs = {"a": [], "b": [], "c": []}; st = P5.copy()
for k, tr in enumerate(SV):
    te = ~tr; g = max(G, key=lambda gg: A(yv[tr], P5[tr] + gg * Dv[tr])); gs.append(g); sc = P5 + g * Dv
    legs["a"].append(A(yv[te], sc[te]) - A(yv[te], P5[te]))
    legs["b"].append(wauc(yv[te], sc[te], WD[te]) - wauc(yv[te], P5[te], WD[te]))
    legs["c"].append(wauc(yv[te], sc[te], WA[te]) - wauc(yv[te], P5[te], WA[te]))
    if k >= 2: st[te] = sc[te]
E = len(yv) // 10; r = np.random.default_rng(1)
P = float(np.mean([(lambda w: wauc(yv, st, w) - wauc(yv, P5, w))(np.repeat(np.bincount(r.integers(0, E, E), minlength=E).astype(float), 10)) > 0 for _ in range(300)]))
for k_, nm in (("a", "val"), ("b", "delay-weighted"), ("c", "activity-weighted")):
    v = legs[k_]; print(f"({k_}) {nm:18s} g {gs} d {np.round(np.array(v) * 1e6).astype(int).tolist()}e-6 sel {np.mean(v[:2]):+.7f} conf {np.mean(v[2:]):+.7f}" + (f" P {P:.3f}" if k_ == "a" else ""), flush=True)
# per-activity table (matched window: user's events in [T0, C4)), val, using the confirm-stitched score
eu = T["e_user"].astype(np.int64); nev = np.bincount(eu[T["e_ts"] < C4], minlength=int(eu.max()) + 1)
ug = nev[eu[T["r_ev"][vri]]]; grp = np.select([ug == 0, ug <= 3, ug <= 14], ["0", "1-3", "4-14"], "15+"); conf = ~np.zeros(len(yv), bool)
for gname in ("0", "1-3", "4-14", "15+"):
    mm = grp == gname; print(f"   activity {gname:5s}: {mm.sum() // 10:6d} events, delta (confirm-stitched) {(A(yv[mm], st[mm]) - A(yv[mm], P5[mm])) * 1e6:+.1f}e-6", flush=True)
# (d) d6
yd = L("box/work/combo13/box5_d6_y.npy").astype(int); keep = ~np.isin(T["r_ev"][d6r], np.unique(T["r_ev"][vri]))
B0 = pr(L("box/work/combo13/box5_d6_base_va.npy")); X = [zs(L("box/work/bu08/magpie_d6_f24.npy")), zs(L("box/work/bu08/magpie_d6_r102.npy")), zs(L("box/work/bu08/wolf_w6b_d6.npy"))]
GG = [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.27]; SD = halves(len(yd)); dd = []
for tr in SD:
    trm = tr & keep; te = ~tr & keep; g3 = [0.18, 0.0, 0.15]
    for _ in range(2):
        for j in range(3): g3[j] = max(GG, key=lambda v: A(yd[trm], (B0 + sum((v if i == j else g3[i]) * X[i] for i in range(3)))[trm]))
    b = B0 + sum(g3[i] * X[i] for i in range(3)); g = max(G, key=lambda gg: A(yd[trm], b[trm] + gg * Dd[trm])); dd.append((g, A(yd[te], b[te] + g * Dd[te]) - A(yd[te], b[te])))
print(f"(d) d6 primary       g {[q[0] for q in dd]} d {np.round([q[1] * 1e6 for q in dd]).astype(int).tolist()}e-6 mean {np.mean([q[1] for q in dd]):+.7f}", flush=True)
ok = all(np.mean(legs[k][2:]) > 0 for k in "abc") and P >= 0.85 and np.mean([q[1] for q in dd]) > 0
print("R176 PASS" if ok else "R176 fail", flush=True)
np.save("box/work/delay/box1_r176_D_va.npy", Dv.astype(np.float32)); np.save("box/work/delay/box1_r176_D_d6.npy", Dd.astype(np.float32)); np.save("box/work/delay/box1_r176_D_ev.npy", Dev.astype(np.float32))
