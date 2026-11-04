#!/usr/bin/env python3
"""vincent: independent R170 read (two-origin blend weights), declared 10:3x before any number.
Inputs (shared with box3, fit independent): X4 = C4 member matrix (pool va order, manifest column order), X3 = C3 member matrix
(box3_c3_rows order; NaN columns = member on the fallback), y3 = box3_c3_y, NB = P5's non-blend column (0b9b8168).
Per house split (rng 0, select {0,1} / confirm {2,3}):
  ARM C4 : Caruana-48 (with replacement, rank-avg of probit-rank member scores) fit on the C4 train half only
  ARM 2O : held members (no C3 file) frozen at ARM C4's counts; the remaining 48 - sum(held) Caruana steps over C3-present
           members on 0.5 AUC_C3(available-only blend) + 0.5 AUC_C4(frozen + available) (mirrors box3 caruana_held, mia 11:03)
  score  : probit(rank(blend)) + NB on the C4 test half; delta = AUC(2O) - AUC(C4)
Per-half bootstrap on the confirm halves (box5 09:14 form). No bagging (minimal harness; box3's is BAG-16).
  X4=.. X3=.. python box/vincent_r170.py"""
import os, sys; sys.path.insert(0, "box"); import numpy as np
import vincent_gate as G
from sklearn.metrics import roc_auc_score as AUC
from multiprocessing.pool import ThreadPool
TP = ThreadPool(int(os.environ.get('NT', 4))); STEPS = int(os.environ.get('STEPS', 48))
X4 = np.load(os.environ["X4"]).astype(np.float64); X3 = np.load(os.environ["X3"]).astype(np.float64)
y4 = G.y; y3 = np.load(os.environ.get("Y3", "vin/r170/box3_c3_y.npy")).astype(int).ravel()
NB = np.load(os.environ.get("NB", "vin/r170/box3_P5_nonblend_va.npy")).astype(np.float64).ravel()
DW = np.load(os.environ.get("DW", "vin/out/vincent_delayw_va.npy")).astype(np.float64).ravel()   # delay weights (12:33 leg)
_T = np.load("data/train.npz"); HV = np.repeat((_T["e_ts"][_T["r_ev"][G.Z["va_rowidx"]][::10]] - 1737676800) / 3600.0, 10); LAST = (HV >= 66); DAYV = (HV // 24).astype(int)
_E = np.load("data/eval.npz"); _de = ((_E["e_ts"] - 1737936000) // 86400).astype(int); ESH = np.bincount(_de, minlength=7) / len(_de)   # eval day shares 0-6   # mia 12:34: [66,72) bin alone
K = X4.shape[1]; has3 = ~np.isnan(X3).all(0)
P4 = np.column_stack([G.pr(X4[:, j]) for j in range(K)])
P3 = np.column_stack([G.pr(X3[:, j]) if has3[j] else np.zeros(len(y3)) for j in range(K)])
print(f"members {K}, with C3 {has3.sum()}; C3 rows {len(y3)}", flush=True)
def caruana(P, y, steps=None):
    steps = steps or STEPS; cnt = np.zeros(K); cur = np.zeros(len(y))
    for t in range(steps):
        sc = TP.map(lambda j: AUC(y, cur + P[:, j]), range(K)); b = int(np.argmax(sc)); cnt[b] += 1; cur = cur + P[:, b]
    return cnt
def caruana_held(P4h, y4h, P3, y3, held_cnt, steps=None):
    """mirror of box3 caruana_held (mia 11:03 spec): held members frozen at the control's counts; 48 - sum(held) steps over the
    available (C3-present) members on 0.5 AUC_C3(available-only blend) + 0.5 AUC_C4(frozen + available blend)."""
    steps = steps or STEPS; cnt = held_cnt.astype(float).copy(); av = np.where(has3)[0]
    c4 = P4h @ cnt; c3 = np.zeros(len(y3))
    for t in range(steps - int(cnt.sum())):
        sc = TP.map(lambda j: 0.5 * AUC(y3, c3 + P3[:, j]) + 0.5 * AUC(y4h, c4 + P4h[:, j]), av); b = av[int(np.argmax(sc))]
        cnt[b] += 1; c4 = c4 + P4h[:, b]; c3 = c3 + P3[:, b]
    return cnt
res = []
for k, tr in enumerate(G.SPL):
    te = ~tr
    cC4 = caruana(P4[tr], y4[tr])
    held = np.where(has3, 0, cC4); print(f"  HELD at C4 counts: {[int(i) for i in np.where(~has3)[0]]} sum {int(held.sum())}", flush=True)
    c2O = caruana_held(P4[tr], y4[tr], P3, y3, held)
    sC4 = G.pr(P4 @ cC4) + NB; s2O = G.pr(P4 @ c2O) + NB
    d = AUC(y4[te], s2O[te]) - AUC(y4[te], sC4[te]); res.append((d, sC4, s2O))
    dw = AUC(y4[te], s2O[te], sample_weight=DW[te]) - AUC(y4[te], sC4[te], sample_weight=DW[te]); res[-1] = res[-1] + (dw,)
    pdd = [AUC(y4[te & (DAYV == q)], s2O[te & (DAYV == q)]) - AUC(y4[te & (DAYV == q)], sC4[te & (DAYV == q)]) for q in (0, 1, 2)]
    tl = te & LAST; dl = AUC(y4[tl], s2O[tl]) - AUC(y4[tl], sC4[tl]); res[-1] = res[-1] + (dl, pdd)
    print(f"half {k}: delta {d * 1e6:+.1f}e-6 | delay-weighted {dw * 1e6:+.1f}e-6 | [66,72) bin only {dl * 1e6:+.1f}e-6 ({int(tl.sum() // 10)} ev) | counts changed {int(np.abs(c2O - cC4).sum())} / {2 * STEPS}", flush=True)
ds = np.array([r[0] for r in res])
r = np.random.default_rng(1); B = 1000; bd = np.zeros(B)
for k in (2, 3):
    te = np.where(~G.SPL[k])[0]; ev = np.unique(te // 10); a, b = res[k][2], res[k][1]
    for i in range(B):
        e = r.choice(ev, len(ev)); idx = (e[:, None] * 10 + np.arange(10)).ravel(); bd[i] += 0.5 * (AUC(y4[idx], a[idx]) - AUC(y4[idx], b[idx]))
print(f"R170 vincent: select [{ds[0]*1e6:+.1f} {ds[1]*1e6:+.1f}] / confirm [{ds[2]*1e6:+.1f} {ds[3]*1e6:+.1f}]e-6, mean {ds.mean():+.7f}, per-half P {(bd > 0).mean():.3f}, p10 {np.percentile(bd, 10):+.7f}")

dws = np.array([r[3] for r in res]); r = np.random.default_rng(1); bw = np.zeros(B)
for k in (2, 3):
    te = np.where(~G.SPL[k])[0]; ev = np.unique(te // 10); a, b = res[k][2], res[k][1]
    for i in range(B):
        e = r.choice(ev, len(ev)); idx = (e[:, None] * 10 + np.arange(10)).ravel()
        bw[i] += 0.5 * (AUC(y4[idx], a[idx], sample_weight=DW[idx]) - AUC(y4[idx], b[idx], sample_weight=DW[idx]))
print(f"R170 vincent DELAY-WEIGHTED: select [{dws[0]*1e6:+.1f} {dws[1]*1e6:+.1f}] / confirm [{dws[2]*1e6:+.1f} {dws[3]*1e6:+.1f}]e-6, mean {dws.mean():+.7f}, per-half P {(bw > 0).mean():.3f}, p10 {np.percentile(bw, 10):+.7f}")
dl4 = np.array([r[4] for r in res]); print(f"R170 vincent [66,72)-bin only: [{' '.join(f'{x*1e6:+.1f}' for x in dl4)}]e-6, mean {dl4.mean():+.7f}")
pd_ = np.array([r[5] for r in res]); m = pd_.mean(0); nev = np.array([(DAYV[::10] == q).sum() for q in (0, 1, 2)])
sl, ic = np.polyfit([0, 1, 2], m, 1, w=np.sqrt(nev)); ext = sum(ESH[q] * (ic + sl * q) for q in range(7))
print(f"R170 vincent PER-DAY (4-half mean) d0 {m[0]*1e6:+.1f} d1 {m[1]*1e6:+.1f} d2 {m[2]*1e6:+.1f} e-6 | confirm-halves d2 {pd_[2:,2].mean()*1e6:+.1f}e-6 | line slope {sl*1e6:+.1f}e-6/day -> EXTRAPOLATED to eval day mix (0-6, shares {' '.join(f'{x:.3f}' for x in ESH)}) {ext:+.7f}")
