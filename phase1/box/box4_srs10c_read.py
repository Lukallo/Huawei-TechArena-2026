#!/usr/bin/env python3
"""box4 JOB-adarsh-r8-7 (pre-registered in the box4 19:4x message): SRS10c REPLACES L22 in B+L22.
Bases: pr(B) = box5_BL22 - 0.79 * 0.010 * z(L22B30) on each side (raymond_add_col: z = VAL 0.1/99.9 clip, VAL clipped mean / sd),
accepted only if it reproduces box5's published B AUCs (val 0.819524, d6 fresh 0.844245).
ARMS (fixed g, no selection; 2 arms -> P >= 0.975 each): pr(B) + 0.79 * g * z(SRS10c) with g = 0.010 and g = 0.015,
DECISION = arm minus B+L22 (the counted file). Val: house halves (default_rng(0), 2 reps) -> 4 halves, all must be > 0 on std,
delay-w (0cdf0336), activity-w (bd621b61); event-bootstrap P on the confirm halves {2, 3}; leg 5 = the swap's variance cost = event-shuffle cost of SRS10c at g minus that of
L22 at 0.010, each measured against B, confirm mean >= 2 |cost|. d6: fresh events, same arms vs B+L22-like d6, bootstrap P.
"""
import hashlib
import numpy as np
from scipy.stats import rankdata

md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def ld(p, want): got = md5(p); assert got == want, f"{p} {got} != {want}"; return np.load(p).astype(np.float64).ravel()
R = "box/work/l1/read/"; Q = "../box4_r98/"; S = "box/work/srs10c/"
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(np.int8); vri = Z["va_rowidx"]; n = len(y); E = n // 10
BLv = ld(R + "box5_BL22_va.npy", "80d4e368"); BLd = ld(R + "box5_BL22_d6.npy", "43ad953d")
L22v = ld(S + "lev2_L22B30_va.npy", "743adf6e")
dw = ld(Q + "r174/vincent_delayw_va.npy", "0cdf0336"); aw = ld(Q + "h33/butch_actw4d_fine_va.npy", "bd621b61")
y6 = np.load(Q + "d6/box5_d6_y.npy").astype(np.int8); fresh = np.load(R + "box5_d6_fresh_mask.npy").astype(bool); assert md5(R + "box5_d6_fresh_mask.npy") == "66fd0041"


def auc(s, yy, w=None):
    o = np.argsort(s, kind="stable"); yy = yy[o]; ww = np.ones(len(s)) if w is None else w[o]
    wp = ww * yy; wn = ww * (1 - yy); cn = np.cumsum(wn) - wn; return (wp * cn).sum() / (wp.sum() * wn.sum())


def zval(va, other):
    lo, hi = np.percentile(va, [0.1, 99.9]); v = np.clip(va, lo, hi); return (np.clip(other, lo, hi) - v.mean()) / v.std()


import glob
L22d = np.load(glob.glob(S + "l22/**/lev2_L22B30_d6.npy", recursive=True)[0]).astype(np.float64).ravel()
SRv = np.load(glob.glob(S + "zip/**/lev3_SRS10c_va.npy", recursive=True)[0]).astype(np.float64).ravel()
SRd = np.load(glob.glob(S + "zip/**/lev3_SRS10c_d6.npy", recursive=True)[0]).astype(np.float64).ravel()
print("md5 L22B30_d6", md5(glob.glob(S + "l22/**/lev2_L22B30_d6.npy", recursive=True)[0]), "SRS10c va / d6",
      md5(glob.glob(S + "zip/**/lev3_SRS10c_va.npy", recursive=True)[0]), md5(glob.glob(S + "zip/**/lev3_SRS10c_d6.npy", recursive=True)[0]), flush=True)
Bv = BLv - 0.79 * 0.010 * zval(L22v, L22v); Bd = BLd - 0.79 * 0.010 * zval(L22v, L22d)
aBv, aBd = auc(Bv, y), auc(Bd[fresh], y6[fresh])
print(f"recovered pr(B): val {aBv:.6f} (box5 0.819524), d6 fresh {aBd:.6f} (box5 0.844245); B+L22 val {auc(BLv, y):.6f} d6 {auc(BLd[fresh], y6[fresh]):.6f}", flush=True)
assert abs(aBv - 0.819524) < 1.5e-6 and abs(aBd - 0.844245) < 1.5e-6, "B not reproduced"
zs_v, zs_d = zval(SRv, SRv), zval(SRv, SRd)

rng = np.random.default_rng(0); halves = []
for _ in range(2):
    p = rng.permutation(E); h = np.zeros(E, bool); h[p[: E // 2]] = True; halves += [np.repeat(h, 10), np.repeat(~h, 10)]


def boot(a, b, m, yy, B=300, seed=5):
    idx = np.flatnonzero(m[::10]); r = np.random.default_rng(seed); k = 0
    for _ in range(B):
        e = r.choice(idx, len(idx)); rows = (e[:, None] * 10 + np.arange(10)).ravel(); k += auc(b[rows], yy[rows]) > auc(a[rows], yy[rows])
    return k / B


import os
RIDER = os.environ.get("RIDER") == "1"   # box4 20:2x: keep L22 (B+L22) and ADD SRS10c on top at g in (0.005, 0.010)
for g in ((0.005, 0.010) if RIDER else (0.010, 0.015)):
    arm = (BLv if RIDER else Bv) + 0.79 * g * zs_v; d = lambda m, w=None: (auc(arm[m], y[m], None if w is None else w[m]) - auc(BLv[m], y[m], None if w is None else w[m])) * 1e6
    st = [d(h) for h in halves]; dl = [d(h, dw) for h in halves]; ac = [d(h, aw) for h in halves]
    r2 = np.random.default_rng(7); sh = zs_v.reshape(-1, 10)
    sc = lambda zz, gg: np.mean([[(auc((Bv + 0.79 * gg * zz.reshape(-1, 10)[r2.permutation(E)].ravel())[h], y[h]) - auc(Bv[h], y[h])) * 1e6
                                  for h in (halves[2], halves[3])] for _ in range(3)])
    cost = sc(zs_v, g) if RIDER else sc(zs_v, g) - sc(zval(L22v, L22v), 0.010)   # rider: plain cost of SRS10c at g; swap = cost(SRS10c @ g) - cost(L22 @ 0.010), each vs B
    P = [boot(BLv, arm, halves[h], y) for h in (2, 3)]
    armd = (BLd if RIDER else Bd) + 0.79 * g * zval(SRv, SRd); d6 = (auc(armd[fresh], y6[fresh]) - auc(BLd[fresh], y6[fresh])) * 1e6; P6 = boot(BLd, armd, fresh, y6)
    cm = np.mean(st[2:]); ok = all(x > 0 for x in st + dl + ac) and min(P) >= 0.975 and cm >= 2 * abs(cost) and d6 > 0 and P6 >= 0.975
    print(f"{'SRS10c RIDER on B+L22' if RIDER else 'SRS10c-for-L22'} g {g}: std {['%+.1f' % x for x in st]} delay {['%+.1f' % x for x in dl]} act {['%+.1f' % x for x in ac]} "
          f"| confirm mean {cm:+.1f} P {P[0]:.3f}/{P[1]:.3f} shuffle-swap cost {cost:+.1f} | d6 fresh {d6:+.1f} P {P6:.3f} -> {'PASS' if ok else 'FAIL'}", flush=True)
