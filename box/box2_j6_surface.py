#!/usr/bin/env python3
"""box2 J6 temperature surface read-out (pre-registered 4 Nov ~09:05, box/MESSAGES.md). Per arm (BETA, BUA):
column = std(within-event-demeaned log of the 8-seed MEAN predictive share) per side (jules dualgate avgcol).
(a) VAL ADD on P5: box2 house-split P5 base (box/work/gridE/base.npz); g grid [-0.05, 0.08] step 0.0025 on train half k; delta on
    test half; select {0,1} / confirm {2,3}; confirm-half 1000-event bootstrap.
(b) D6 ADD: base = probit(box5_d6_base) + A (magpie_d6_f24, magpie_d6_r102, wolf_w6b_d6; g's refit per train half by coordinate
    ascent on [0, 0.4]) + g * col; 4 halves default_rng(0); confirm halves {2,3} bootstrap (jules dualgate).
(c) d6 within sign: the column's event-mean sd is printed (≈ 0 => the column is within-event, (c) = sign of (b))."""
import sys, numpy as np
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score as A
J = "/home/dcvetkovic/work/perftest/job_j6"; R = "/home/dcvetkovic/work/perftest/Huawei-TechArena-2026"; C = "/home/dcvetkovic/work/perftest/combo_in"
L = lambda p: np.load(p).astype(np.float64).ravel(); z = lambda v: (v - v.mean()) / v.std()


def col(B, U, side, seeds=range(8)):
    tg = lambda s: f"b{B}_bua{U}" + (f"_s{s}" if s else "")
    S = np.mean([np.load(f"{J}/jout/jclraw_{tg(s)}_{side}.npy").astype(np.float64) for s in seeds], 0).reshape(-1, 10)
    l = np.log(S + 1e-12); return z((l - l.mean(1, keepdims=True)).ravel())


GR = np.round(np.arange(-0.05, 0.0801, 0.0025), 4)
Bz = np.load(f"{R}/box/work/gridE/base.npz"); yv, TRv, BASE = Bz["y"].astype(int), Bz["tr"], Bz["base"]; Ev = len(yv) // 10
T = np.load(f"{R}/data/train.npz"); r6 = np.load(f"{J}/in/magpie_d6_rows.npy"); y6 = T["r_click"][r6].astype(np.int8); n6 = len(y6); E6 = n6 // 10
b06 = ndtri(np.clip(L(f"{C}/box5_d6_base_va.npy"), 1e-7, 1 - 1e-7))
F6 = [z(L(f"{J}/in/magpie_d6_f24.npy")), z(L(f"{J}/in/magpie_d6_r102.npy")), z(L(f"{C}/wolf_w6b_d6.npy"))]
GA = np.round(np.arange(0, 0.401, 0.02), 3)
rng = np.random.default_rng(0); S6 = []
for _ in range(2):
    h = np.repeat(rng.random(E6) < 0.5, 10); S6 += [h, ~h]
A6 = []
for tr in S6:     # A part (f24 / R102 / W6b at d6) refit per half, independent of the candidate
    g3 = [0.0] * 3
    for _ in range(2):
        for j in range(3):
            g3[j] = max(GA, key=lambda v: A(y6[tr], (b06 + sum((v if i == j else g3[i]) * F6[i] for i in range(3)))[tr]))
    A6.append(b06 + sum(g3[i] * F6[i] for i in range(3)))


def boot(y, pairs, E, rb):
    out = []
    for _ in range(1000):
        v = []
        for (te, s, ref) in pairs:
            ev = np.unique(np.flatnonzero(te) // 10); e = rb.choice(ev, len(ev)); i = (e[:, None] * 10 + np.arange(10)).ravel()
            v.append(A(y[i], s[i]) - A(y[i], ref[i]))
        out.append(np.mean(v))
    out = np.array(out); return (out > 0).mean(), np.percentile(out, 10)


ARMS = [(B, U) for B in (10, 12, 14) for U in (0.3, 0.45)]
if len(sys.argv) > 1: ARMS = [ARMS[int(sys.argv[1])]]
for B, U in ARMS:
    cv, c6 = col(B, U, "va"), col(B, U, "d6")
    dv, gv, pv = [], [], []
    for k in range(4):
        tr, te = TRv[k], ~TRv[k]; b = BASE[k]
        g = max(GR, key=lambda v: A(yv[tr], (b + v * cv)[tr])); gv.append(float(g))
        dv.append(A(yv[te], (b + g * cv)[te]) - A(yv[te], b[te])); pv.append((te, b + g * cv, b))
    Pv, qv = boot(yv, pv[2:], Ev, np.random.default_rng(7)); dv = np.array(dv)
    d6, g6, p6 = [], [], []
    for k, tr in enumerate(S6):
        te = ~tr; a = A6[k]; g = max(GR, key=lambda v: A(y6[tr], (a + v * c6)[tr])); g6.append(float(g))
        d6.append(A(y6[te], (a + g * c6)[te]) - A(y6[te], a[te])); p6.append((te, a + g * c6, a))
    P6, q6 = boot(y6, p6[2:], E6, np.random.default_rng(1)); d6 = np.array(d6)
    emsd = np.repeat(c6.reshape(-1, 10).mean(1), 10).std()
    print(f"B{B} BUA{U}: VAL ADD 4-half {dv.mean():+.7f} sel [{dv[0]*1e6:+.1f} {dv[1]*1e6:+.1f}] conf [{dv[2]*1e6:+.1f} {dv[3]*1e6:+.1f}]e-6 g {gv} P {Pv:.3f} p10 {qv:+.6f} | "
          f"D6 ADD 4-half {d6.mean():+.7f} [{' '.join(f'{x*1e6:+.1f}' for x in d6)}]e-6 g {g6} conf P {P6:.3f} | d6 event-mean sd {emsd:.4f} (within sign {'+' if d6.mean() > 0 else '-'})", flush=True)
