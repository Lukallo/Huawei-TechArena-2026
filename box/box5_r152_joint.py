#!/usr/bin/env python3
"""R152 joint (box5): fresh day-6 re-gate of a bundle of offset columns on box5's day-6 split (box5_d6_rows / box5_d6_base_va / box5_d6_y on
box-results-3). REF = probit(rank(day-6 base)). Each component column c_k (one value per day-6 row): standardised; an 'event' column is used as is
(constant per event), a 'within' column is demeaned per event first. Score = REF + sum_k g_k c_k, the g's refit JOINTLY on each house train half by
coordinate ascent (3 sweeps, grid G_MIN..G_MAX step 0.0025 per g; a pre-weighted composite like box1_gA5 gets g on a x-multiplier grid 0..3);
scored on the test half vs REF. Halves rng 0: select {0,1}, confirm {2,3}. Joint delta per half + 1000-event bootstrap at the median g's; then the
same with each component removed (remove-one = joint - joint without k).
Bootstrap (oldboy 02:51 fix): STITCHED out-of-sample, each event scored with the g's fitted on the confirm half where it was a test event
(box3_bundle.py style), then 1000 event resamples; 10-row runs + labels asserted against box5_d6_rows; multiplier grid -1..3 (sign flips visible).
  COMP='name:file:kind[:mult]' ... python box/box5_r152_joint.py
"""
import os
import sys

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

D = os.environ.get("D6", "box/work/box5_r152/")
base = np.load(os.environ.get("BASEF", D + "box5_d6_base_va.npy")).astype(np.float64); y = np.load(D + "box5_d6_y.npy").astype(int); N = len(y); NE = N // 10
Rd6 = np.load(D + "box5_d6_rows.npy"); Tz = np.load("data/train.npz"); evd = Tz["r_ev"][Rd6]
assert len(Rd6) == N and np.array_equal(Tz["r_click"][Rd6].astype(int), y) and (evd.reshape(-1, 10) == evd.reshape(-1, 10)[:, :1]).all(), "d6 rows / labels / 10-row runs"
REF = norm.ppf(rankdata(base) / (N + 1))
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
comps = []
for spec in sys.argv[1:]:
    parts = spec.split(":"); name, f, kind = parts[0], parts[1], parts[2]; mult = len(parts) > 3
    c = np.load(f).astype(np.float64).ravel(); assert len(c) == N, (name, len(c))
    if not mult:
        c = c - em(c) if kind == "within" else c; c = (c - c.mean()) / c.std()
    comps.append((name, c, np.round(np.arange(-1.0, 3.01, 0.25), 2) if mult else np.round(np.arange(-0.05, float(os.environ.get('GMAX', 0.1)) + 1e-4, float(os.environ.get('GSTEP', 0.0025))), 4)))
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(NE) < 0.5, 10); splits += [h, ~h]
rb = np.random.default_rng(1); BS = [rb.choice(NE, NE) for _ in range(1000)]


def fit(idx, tr):
    g = np.zeros(len(idx))
    for _ in range(int(os.environ.get('SWEEPS', 3))):
        for j, k in enumerate(idx):
            rest = REF + sum(g[i] * comps[kk][1] for i, kk in enumerate(idx) if i != j)
            g[j] = max(comps[k][2], key=lambda v: AUC(y[tr], rest[tr] + v * comps[k][1][tr]))
    return g


def joint(idx):
    if not idx:
        return np.zeros(4), [], 1.0, 0.0
    dl, gs = [], []
    for tr in splits:
        te = ~tr; g = fit(idx, tr); gs.append(g); s = REF + sum(g[i] * comps[k][1] for i, k in enumerate(idx)); dl.append(AUC(y[te], s[te]) - AUC(y[te], REF[te]))
    s = REF.copy()
    for h in (2, 3):
        te = ~splits[h]; s[te] = (REF + sum(gs[h][i] * comps[k][1] for i, k in enumerate(idx)))[te]   # stitched, out-of-sample
    bs = np.array([(lambda i: AUC(y[i], s[i]) - AUC(y[i], REF[i]))((e[:, None] * 10 + np.arange(10)).ravel()) for e in BS])
    return np.array(dl), gs, (bs > 0).mean(), np.percentile(bs, 10)


print(f"day-6 base AUC {AUC(y, base):.5f}; components {[c[0] for c in comps]}", flush=True)
_HE = [np.flatnonzero(~splits[h][::10]) for h in (2, 3)]
def _boot(sb, sa, BS):   # BOOTMODE=perhalf: AUC delta within each confirm test half on the resampled events, averaged (no cross-half score comparison)
    if os.environ.get("BOOTMODE", "stitched") != "perhalf":
        return np.array([(lambda i: AUC(y[i], sb[i]) - AUC(y[i], sa[i]))((e[:, None] * 10 + np.arange(10)).ravel()) for e in BS])
    rh = [np.random.default_rng(11 + h) for h in range(len(_HE))]   # resample len(ev) events WITHIN each half (fix: was NE draws = 2x the half)
    return np.array([np.mean([(lambda i: AUC(y[i], sb[i]) - AUC(y[i], sa[i]))((ev[r.integers(0, len(ev), len(ev))][:, None] * 10 + np.arange(10)).ravel())
                              for ev, r in zip(_HE, rh)]) for _ in BS])
SETA = [i for i, c in enumerate(comps) if c[0] in os.environ.get("SETA", "").split(",") if c[0]]
if SETA:   # A/B mode: P5-like stack A vs B176-like stack B (= all other components), both fitted per train half; delta B - A per half + bootstrap
    SETB = [i for i in range(len(comps)) if i not in SETA]
    def fitted(idx, tr):
        g = fit(idx, tr); return REF + sum(g[i] * comps[k][1] for i, k in enumerate(idx)), g
    dd, ga, gb, SA = [], [], [], []
    for tr in splits:
        te = ~tr; sa, g1 = fitted(SETA, tr); sb, g2 = fitted(SETB, tr); ga.append(g1); gb.append(g2); SA.append(sa); dd.append(AUC(y[te], sb[te]) - AUC(y[te], sa[te]))
    dd = np.array(dd); ma, mb = np.median(np.array(ga)[2:], 0), np.median(np.array(gb)[2:], 0)
    sa, sb = REF.copy(), REF.copy()
    for h in (2, 3):   # stitched out-of-sample: each event scored with the g's of the confirm half where it was TEST
        te = ~splits[h]; sa[te] = (REF + sum(ga[h][i] * comps[k][1] for i, k in enumerate(SETA)))[te]; sb[te] = (REF + sum(gb[h][i] * comps[k][1] for i, k in enumerate(SETB)))[te]
    bs = _boot(sb, sa, BS)
    print(f"A/B day6: B={[comps[k][0] for k in SETB]} vs A={[comps[k][0] for k in SETA]}: select [{dd[0]:+.6f} {dd[1]:+.6f}] | confirm [{dd[2]:+.6f} {dd[3]:+.6f}] "
          f"(mean {dd[2:].mean():+.6f}) | 4-half {dd.mean():+.6f}; boot P {(bs > 0).mean():.2f} p10 {np.percentile(bs, 10):+.6f}; g_A {np.round(ma, 4).tolist()} g_B {np.round(mb, 4).tolist()}", flush=True)
    RM = [x for x in os.environ.get("REMOVE", "").split(",") if x]
    for k in SETB:
        if RM and comps[k][0] not in RM:
            continue
        rest = [i for i in SETB if i != k]; d2 = []
        for h, tr in enumerate(splits):   # A's fit per half is cached (A does not change across remove-ones)
            te = ~tr; sa = SA[h]; sb, _ = fitted(rest, tr) if rest else (REF, None); d2.append(AUC(y[te], sb[te]) - AUC(y[te], sa[te]))
        d2 = np.array(d2); print(f"  remove {comps[k][0]:14s}: B-A without it {d2.mean():+.6f} -> its share {dd.mean() - d2.mean():+.6f} (confirm {dd[2] - d2[2]:+.6f} {dd[3] - d2[3]:+.6f})", flush=True)
    raise SystemExit(0)
allk = list(range(len(comps))); dl, gs, p, q10 = joint(allk)
print(f"JOINT day6: select [{dl[0]:+.6f} {dl[1]:+.6f}] | confirm [{dl[2]:+.6f} {dl[3]:+.6f}] (mean {dl[2:].mean():+.6f}) | 4-half {dl.mean():+.6f}; "
      f"boot P {p:.2f} p10 {q10:+.6f}; median confirm g {np.round(np.median(np.array(gs)[2:], 0), 4).tolist()}", flush=True)
if len(comps) > 1:
    for k in allk:
        d2, _, _, _ = joint([i for i in allk if i != k])
        print(f"  remove {comps[k][0]:22s}: joint without {d2.mean():+.6f} -> its share {dl.mean() - d2.mean():+.6f} (confirm halves {dl[2] - d2[2]:+.6f} {dl[3] - d2[3]:+.6f})", flush=True)
