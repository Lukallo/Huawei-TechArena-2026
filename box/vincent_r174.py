#!/usr/bin/env python3
"""vincent: R174 second harness, ACTIVITY-CONDITIONED blend weights (pre-registered MESSAGES 12:5x, before any code / number).
Activity = #events of the user in the 4-day window before the cut (val [C0, C4)); groups LIGHT 0-3 (incl. cold), MEDIUM 4-10,
HEAVY >= 11. Members = X4 (box3_r170_X_c4, 29 cols, pool order). Per house split (rng 0, select {0,1} / confirm {2,3}):
  CONTROL : one Caruana-48 (with replacement) on the C4 train half, all users
  ARM     : three Caruana-48 fits, one per group, each on that group's train-half rows; each row scored with its group's counts
  score   : probit(rank(blend)) + P5's non-blend column (offsets frozen at P5's g's), on the held-out half
Reads: standard; ACTIVITY-weighted (AW file, primary, weighted AUC + weighted per-half boot); delay-weighted (DW); per-group
delta (light / medium / heavy + cold row); per-day d0 / d1 / d2 + line extrapolated to eval's day mix. No bagging.
  X4=.. [AW=..] python box/vincent_r174.py"""
import os, sys; sys.path.insert(0, "box"); import numpy as np
import vincent_gate as G
from sklearn.metrics import roc_auc_score as AUC
from multiprocessing.pool import ThreadPool
TP = ThreadPool(int(os.environ.get("NT", 4))); STEPS = int(os.environ.get("STEPS", 48)); B = 1000
X4 = np.load(os.environ.get("X4", "vin/r170/box3_r170_X_c4.npy")).astype(np.float64); y = G.y; N = len(y)
NB = np.load(os.environ.get("NB", "vin/r170/box3_P5_nonblend_va.npy")).astype(np.float64).ravel()
DW = np.load(os.environ.get("DW", "vin/out/vincent_delayw_va.npy")).astype(np.float64).ravel()
AW = np.load(os.environ["AW"]).astype(np.float64).ravel() if os.environ.get("AW") else None
T = np.load("data/train.npz"); Z = G.Z; C4 = 1737676800; D = 86400
vev = T["r_ev"][Z["va_rowidx"]][::10]; vu = T["e_user"][vev].astype(np.int64)
m = (T["e_ts"] >= C4 - 4 * D) & (T["e_ts"] < C4); cnt = np.bincount(T["e_user"][m].astype(np.int64), minlength=int(vu.max()) + 1)[vu]
grp_e = np.where(cnt <= 3, 0, np.where(cnt <= 10, 1, 2)); GRP = np.repeat(grp_e, 10); COLD = np.repeat(cnt == 0, 10)
HV = np.repeat((T["e_ts"][vev] - C4) / 3600.0, 10); DAYV = (HV // 24).astype(int)
_E = np.load("data/eval.npz"); _de = ((_E["e_ts"] - 1737936000) // 86400).astype(int); ESH = np.bincount(_de, minlength=7) / len(_de)
K = X4.shape[1]; P = np.column_stack([G.pr(X4[:, j]) for j in range(K)])
print(f"members {K}; group shares (events) light {np.mean(grp_e == 0):.3f} medium {np.mean(grp_e == 1):.3f} heavy {np.mean(grp_e == 2):.3f} cold {np.mean(cnt == 0):.3f}", flush=True)
def caruana(Pm, yy):
    c = np.zeros(K); cur = np.zeros(len(yy))
    for _ in range(STEPS):
        sc = TP.map(lambda j: AUC(yy, cur + Pm[:, j]), range(K)); b = int(np.argmax(sc)); c[b] += 1; cur = cur + Pm[:, b]
    return c
def wd(a, b, idx, w=None):
    return AUC(y[idx], a[idx], sample_weight=None if w is None else w[idx]) - AUC(y[idx], b[idx], sample_weight=None if w is None else w[idx])
res = []
for k, tr in enumerate(G.SPL):
    te = ~tr; cC = caruana(P[tr], y[tr]); sC = G.pr(P @ cC) + NB
    blend = np.zeros(N); cg = []
    for g in range(3):
        rows = tr & (GRP == g); c = caruana(P[rows], y[rows]); cg.append(c); blend[GRP == g] = (P @ c)[GRP == g]
    sA = G.pr(blend) + NB
    r = dict(std=wd(sA, sC, te), dw=wd(sA, sC, te, DW), aw=wd(sA, sC, te, AW) if AW is not None else np.nan,
             grp=[wd(sA, sC, te & (GRP == g)) for g in range(3)], cold=wd(sA, sC, te & COLD),
             day=[wd(sA, sC, te & (DAYV == q)) for q in (0, 1, 2)], sA=sA, sC=sC)
    res.append(r)
    print(f"half {k}: std {r['std']*1e6:+.1f} | AW {r['aw']*1e6:+.1f} | DW {r['dw']*1e6:+.1f} e-6 | light {r['grp'][0]*1e6:+.1f} medium {r['grp'][1]*1e6:+.1f} heavy {r['grp'][2]*1e6:+.1f} cold {r['cold']*1e6:+.1f} | counts L1 from control: "
          + " ".join(f"{int(np.abs(c - cC).sum())}" for c in cg), flush=True)
def boot(key_w):
    rg = np.random.default_rng(1); bd = np.zeros(B)
    for k in (2, 3):
        te = np.where(~G.SPL[k])[0]; ev = np.unique(te // 10); a, b = res[k]["sA"], res[k]["sC"]
        for i in range(B):
            e = rg.choice(ev, len(ev)); idx = (e[:, None] * 10 + np.arange(10)).ravel(); bd[i] += 0.5 * wd(a, b, idx, key_w)
    return (bd > 0).mean(), np.percentile(bd, 10)
for nm, key, w in (("STANDARD", "std", None), ("DELAY-W", "dw", DW)) + ((("ACTIVITY-W (primary)", "aw", AW),) if AW is not None else ()):
    v = np.array([r[key] for r in res]); Pp, q = boot(w)
    print(f"R174 vincent {nm}: select [{v[0]*1e6:+.1f} {v[1]*1e6:+.1f}] / confirm [{v[2]*1e6:+.1f} {v[3]*1e6:+.1f}]e-6, mean {v.mean():+.7f}, per-half P {Pp:.3f}, p10 {q:+.7f}", flush=True)
gm = np.array([r["grp"] for r in res]).mean(0); cm = np.mean([r["cold"] for r in res]); dm = np.array([r["day"] for r in res]).mean(0)
nev = np.array([(DAYV[::10] == q).sum() for q in (0, 1, 2)]); sl, ic = np.polyfit([0, 1, 2], dm, 1, w=np.sqrt(nev)); ext = sum(ESH[q] * (ic + sl * q) for q in range(7))
print(f"R174 vincent per group (4-half mean): light {gm[0]*1e6:+.1f} medium {gm[1]*1e6:+.1f} heavy {gm[2]*1e6:+.1f} cold {cm*1e6:+.1f} e-6 | per day d0 {dm[0]*1e6:+.1f} d1 {dm[1]*1e6:+.1f} d2 {dm[2]*1e6:+.1f} -> extrapolated eval mix {ext:+.7f}")
