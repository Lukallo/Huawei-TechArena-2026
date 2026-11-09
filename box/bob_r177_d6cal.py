#!/usr/bin/env python3
"""R177 d6 leg under the 16:06 rule (mia / Marsellus): on the ACTUAL P5-like d6 base (box3_r171_X_d6 0feebc2e, 18 members at the
blend counts + P5's d6 offsets), (1) CALIBRATION CHECK: refit each offset's scale on d6 TRAIN halves with the CONTROL blend (P5 counts);
all within 1 +- 0.25 -> the fixed-g d6 leg stands; (2) REFIT LEG (reported regardless): per half, control and arm each get their own
offset scales refit (AUC-maximising Nelder-Mead from scales 1) on the train half; delta arm - control on the TEST half; confirm
halves {2,3} bootstrapped (1000 event resamples). Offsets at P5's g: 0.07 f24 (box1_f24n_sig0_d6), 0.02 R102, 0.034 W6b,
r95 between = event mean of box5_r95off_d6 (= 0.147 m), r95 within = box5_r95off_d6 - its event mean (= 0.059 (z - m)).
Fresh d6 events only (31,165); halves default_rng(0), 2 reps x 2.   DL=<dir> WJ=box/bob_r177_weights_h0.json ARMS=c_bag64x24 python box/bob_r177_d6cal.py
"""
import hashlib, json, os, sys
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
DL = os.environ.get("DL", "."); md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def pinned(name, want):
    p = f"{DL}/{name}"; got = md5(p); assert got == want, f"md5 {name} {got} != {want}"; return p
def wauc(yy, s, w=None):
    u, inv = np.unique(s, return_inverse=True)
    if w is None: w = np.ones(len(s))
    wn = np.bincount(inv, weights=w * (~yy), minlength=len(u)); wp = np.bincount(inv, weights=w * yy, minlength=len(u))
    cn = np.cumsum(wn) - wn
    return float(np.sum(wp * (cn + 0.5 * wn)) / (wn.sum() * wp.sum()))
def wblend(Xm, w): return sum(float(w[k]) * Xm[:, k] for k in range(Xm.shape[1]) if w[k]) / float(np.sum(w))
WJ = json.load(open(os.environ.get("WJ", "box/bob_r177_weights_h0.json"))); cols = WJ["names"]
X6 = np.load(pinned("box3_r171_X_d6.npy", "0feebc2e")).astype(np.float64); N6 = len(X6)
rows = np.load(pinned("box5_d6_rows.npy", "dec258b6")); y6 = np.load(f"{DL}/box5_d6_y.npy").astype(bool)
have = np.flatnonzero(~np.isnan(X6[:1000]).any(0)); assert len(have) == 18; X6d = X6[:, have]
Z = np.load(f"{DL}/p5in_adx__pool_rg__pool_r6_rg.npz"); fresh_ev = ~np.isin(rows.reshape(-1, 10)[:, 0], Z["va_rowidx"]); assert fresh_ev.sum() == 31165
ld = lambda n, m: np.load(pinned(n, m)).astype(np.float64).ravel()
r95 = ld("box5_r95off_d6.npy", "f7b82c80"); r95m = np.repeat(r95.reshape(-1, 10).mean(1), 10)
OFFS = {"f24": 0.07 * ld("box1_f24n_sig0_d6.npy", "195073a9"), "R102": 0.02 * ld("magpie_d6_r102.npy", "90894ee8"), "W6b": 0.034 * ld("wolf_w6b_d6.npy", "a9416101"),
        "r95_between": r95m, "r95_within": r95 - r95m}
onames = list(OFFS); O = np.column_stack([OFFS[k] for k in onames])
fr = np.flatnonzero(np.repeat(fresh_ev, 10)); yF = y6[fr]; OF = O[fr]; EF = len(fr) // 10
def zblend(w): return norm.ppf(rankdata(wblend(X6d, np.asarray(w)[have])) / (N6 + 1))[fr]
rng = np.random.default_rng(0); halves = []
for rep in range(2):
    h = np.repeat(rng.random(EF) < 0.5, 10); halves += [h, ~h]
def fit_scales(z, mask):
    f = lambda s: -wauc(yF[mask], z[mask] + OF[mask] @ s)
    r = minimize(f, np.ones(5), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-9, "maxiter": 3000, "initial_simplex": np.vstack([np.ones(5), np.ones(5) + 0.5 * np.eye(5)])})
    return r.x, -r.fun
zc = zblend(WJ["W"]["ctl_4"])
print("CALIBRATION CHECK (control = P5 counts on the 18 C6 members; scales of P5's offsets refit on each d6 train half, 1 = P5's g):", flush=True)
SC = []
for h in range(4):
    s, a = fit_scales(zc, halves[h]); SC.append(s)
    print(f"  half {h}: " + "  ".join(f"{n} {v:.2f}" for n, v in zip(onames, s)) + f"   (train AUC fixed {wauc(yF[halves[h]], zc[halves[h]] + OF[halves[h]].sum(1)):.6f} -> refit {a:.6f})", flush=True)
SC = np.array(SC); ok = np.all(np.abs(SC - 1) <= 0.25)
print(f"  mean scales: " + "  ".join(f"{n} {v:.2f}" for n, v in zip(onames, SC.mean(0))) + f"  -> {'ALL within 1 +- 0.25: fixed-g d6 leg STANDS' if ok else 'NOT all within 1 +- 0.25: the refit leg below decides'}", flush=True)
for arm in os.environ.get("ARMS", "c_bag64x24").split(","):
    za = zblend(WJ["W"][f"{arm}_4"]); d_fix, d_ref, d_cs, sa_all = [], [], [], []
    for h in range(4):
        te = ~halves[h]; sc, _ = fit_scales(zc, halves[h]); sa, _ = fit_scales(za, halves[h]); sa_all.append(sa)
        d_fix.append(wauc(yF[te], za[te] + OF[te].sum(1)) - wauc(yF[te], zc[te] + OF[te].sum(1)))
        d_ref.append(wauc(yF[te], za[te] + OF[te] @ sa) - wauc(yF[te], zc[te] + OF[te] @ sc))
        d_cs.append(wauc(yF[te], za[te] + OF[te] @ sc) - wauc(yF[te], zc[te] + OF[te] @ sc))
    print(f"R177 {arm} D6 arm scales per half: " + " | ".join(" ".join(f"{v:.2f}" for v in s) for s in sa_all) + f"  ({', '.join(onames)})", flush=True)
    # bootstrap of the REFIT delta on the confirm halves (scales fixed at the train-half fits; events resampled on the test half)
    rb = np.random.default_rng(4); bs = []
    SCs = {h: (fit_scales(zc, halves[h])[0], fit_scales(za, halves[h])[0]) for h in (2, 3)}
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            e = np.flatnonzero((~halves[h])[::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel(); sc, sa = SCs[h]
            tot += wauc(yF[i], za[i] + OF[i] @ sa) - wauc(yF[i], zc[i] + OF[i] @ sc)
        bs.append(tot / 2)
    bs = np.array(bs); p = (bs > 0).mean()
    f = lambda d: f"select [{d[0]*1e6:+.1f} {d[1]*1e6:+.1f}] confirm [{d[2]*1e6:+.1f} {d[3]*1e6:+.1f}]e-6 mean(conf) {np.mean(d[2:])*1e6:+.1f}"
    print(f"R177 {arm} D6 fresh halves, FIXED g (record):        {f(d_fix)}", flush=True)
    print(f"R177 {arm} D6 fresh halves, control's refit scales:  {f(d_cs)}", flush=True)
    print(f"R177 {arm} D6 fresh halves, JOINT REFIT per arm:     {f(d_ref)}; confirm boot P {p:.3f} p10 {np.percentile(bs, 10)*1e6:+.1f}e-6  {'PASS' if np.mean(d_ref[2:]) > 0 and p >= 0.85 else 'FAIL'} (rule: confirm mean > 0, P >= 0.85)", flush=True)
