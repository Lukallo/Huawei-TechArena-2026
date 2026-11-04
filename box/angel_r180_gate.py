#!/usr/bin/env python3
"""angel: FIXED-BASE 5-leg read of an event-level ADD offset on P5 (first read; box3_joint_p5.py is the official gate).
Legs: (1) val, house halves rng(0) x2 reps: g picked on the train half on GRID, paired AUC delta on the test half; select = halves
{0,1}, confirm = {2,3}; per-half event bootstrap P(delta > 0) on the confirm halves. (2) delay-weighted (vincent_delayw_va 0cdf0336)
and (3) activity-weighted (butch_actw4d_fine_va bd621b61) deltas at the same g. (4) d6: P5-like base = box5_d6_base + 0.07 f24 +
0.02 R102 + r95off + 0.034 W6b (all @C6), same 4-half procedure on d6 events; full and FRESH (d6 rows not in the C4 pool).
(5) net bar: confirm gain >= 2 x 0.08 g^2 (Tyler 14:21). Env: D=<download dir with box-results / box-results-3 / run>, Z=<name>.
"""
import hashlib, os, numpy as np
from scipy.stats import rankdata

D = os.environ["D"]; Z = os.environ.get("Z", "r180_r95any")
ld = lambda p, m=None: (lambda v: (v, hashlib.md5(open(p, "rb").read()).hexdigest()[:8]))(np.load(p).astype(np.float64).ravel())
def ok(p, m):
    v, got = ld(p); assert m is None or got == m, f"{p} md5 {got} != {m}"; return v
def std(v):
    z = (v - v.mean()) / v.std(); lo, hi = np.percentile(z, [0.1, 99.9]); return np.clip(z, lo, hi)
from sklearn.metrics import roc_auc_score
def auc(y, s, w=None):                     # fast rank AUC (ties averaged); weighted legs via sklearn
    if w is not None: return roc_auc_score(y, s, sample_weight=w)
    r = rankdata(s); n1 = y.sum(); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
GRID = np.round(np.arange(-0.04, 0.1201, 0.005), 4)

def legs(base, z, y, label, W=None, boot=400):
    N = len(y); E = N // 10; rng = np.random.default_rng(0); halves = []
    for rep in range(2):
        h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
    out = []
    for hi, tr in enumerate(halves):
        te = ~tr; g = float(max(GRID, key=lambda v: auc(y[tr], base[tr] + v * z[tr])))
        d = auc(y[te], base[te] + g * z[te]) - auc(y[te], base[te])
        dw = {k: auc(y[te], base[te] + g * z[te], w[te]) - auc(y[te], base[te], w[te]) for k, w in (W or {}).items()}
        out.append((hi, g, d, dw))
    sel = np.mean([o[2] for o in out[:2]]); con = np.mean([o[2] for o in out[2:]]); gm = np.median([o[1] for o in out])
    # per-half event bootstrap on the confirm halves
    rb = np.random.default_rng(1); P = []
    for hi, g, d, dw in out[2:]:
        te = np.flatnonzero(~halves[hi])[::10] // 10; ev_idx = np.flatnonzero(~halves[hi]).reshape(-1, 10)
        ds = []
        for _ in range(boot):
            pick = ev_idx[rb.integers(0, len(ev_idx), len(ev_idx))].ravel()
            ds.append(auc(y[pick], base[pick] + g * z[pick]) - auc(y[pick], base[pick]))
        P.append(np.mean(np.array(ds) > 0))
    print(f"{label}: g per half {[o[1] for o in out]} | delta e-6 {[round(o[2] * 1e6, 1) for o in out]} | select {sel * 1e6:+.1f} confirm {con * 1e6:+.1f} | per-half boot P {[round(p, 3) for p in P]} | net bar 2x0.08g^2 at g {gm}: {2 * 0.08 * gm ** 2 * 1e6:.1f}e-6 -> {'PASS' if con >= 2 * 0.08 * gm ** 2 and min(P) >= 0.85 and all(o[2] > 0 for o in out[2:]) else 'FAIL'}")
    for k in (W or {}):
        print(f"   {k}-weighted delta e-6 {[round(o[3][k] * 1e6, 1) for o in out]} confirm {np.mean([o[3][k] for o in out[2:]]) * 1e6:+.1f}")
    return out

# ---- val legs ----
P5 = ok(f"{D}/box-results/box2_PROBE_P5_va.npy", "6653aceb"); pool = np.load(f"{D}/run/adx/pool_rg/pool_r6_rg.npz"); y = pool["y_va"].astype(int)
z = std(ok(f"{D}/box-results-3/{Z}_va.npy", None)); assert len(z) == len(P5) == len(y)
WV = ok(f"{D}/box-results-3/vincent_delayw_va.npy", "0cdf0336"); WA = ok(f"{D}/box-results-3/butch_actw4d_fine_va.npy", "bd621b61")
off5 = ok(f"{D}/box-results-3/box3_P5_off_va.npy", "0b40df3c"); r95m = np.repeat(off5.reshape(-1, 10).mean(1), 10)
print(f"{Z} val: corr with P5 score {np.corrcoef(z, P5)[0, 1]:.3f}, with P5's event-level offset sum {np.corrcoef(z, r95m)[0, 1]:.3f}; P5 val AUC {auc(y, P5):.6f}")
legs(P5, z, y, "VAL (P5 fixed base)", W={"delay": WV, "activity": WA})
# ---- d6 legs on the P5-like base ----
T = np.load(f"{D}/run/data/train.npz"); d6r = np.load(f"{D}/box-results-3/box5_d6_rows.npy").astype(np.int64)
y6 = np.load(f"{D}/box-results-3/box5_d6_y.npy").astype(int).ravel(); assert len(y6) in (len(d6r), len(d6r) // 10)
if len(y6) == len(d6r) // 10: y6 = np.repeat(y6, 10)
assert (T["r_click"][d6r].astype(int) == y6).all(), "d6 labels mismatch"
base6 = ok(f"{D}/box-results-3/box5_d6_base_va.npy", "da28d481")
if len(base6) == len(d6r) // 10: base6 = np.repeat(base6, 10)
f24 = ok(f"{D}/box-results-3/magpie_d6_f24.npy", "6f3a4afd"); r102 = ok(f"{D}/box-results-3/magpie_d6_r102.npy", "90894ee8")
r95 = ok(f"{D}/box-results-3/box5_r95off_d6.npy", "f7b82c80"); w6b = ok(f"{D}/box-results-3/wolf_w6b_d6.npy", "a9416101")
rep = lambda v: np.repeat(v, 10) if len(v) == len(d6r) // 10 else v
p5l = base6 + 0.07 * rep(f24) + 0.02 * rep(r102) + rep(r95) + 0.034 * rep(w6b)
z6 = std(rep(ok(f"{D}/box-results-3/{Z}_d6.npy", None)))
print(f"d6: {len(d6r) // 10:,} events; P5-like base AUC {auc(y6, p5l):.6f} (base alone {auc(y6, base6):.6f})")
legs(p5l, z6, y6, "D6 full (P5-like base)")
fresh = ~np.isin(d6r, pool["va_rowidx"]); fe = fresh.reshape(-1, 10).all(1); assert (fe == fresh.reshape(-1, 10).any(1)).all()
m = np.repeat(fe, 10); print(f"d6 FRESH (not in the C4 pool): {fe.sum():,} events")
legs(p5l[m], z6[m], y6[m], "D6 fresh")
