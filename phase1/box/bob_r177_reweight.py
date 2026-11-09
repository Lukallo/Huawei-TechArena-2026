#!/usr/bin/env python3
"""R177 ROBUST RE-WEIGHTING of P5's own 29 members (bob; pre-registered in MESSAGES 15:5x UTC 4 Nov, before any read).
Hypothesis: P5's bag-16 Caruana-48 counts are fit to one val period; a smoother blend of the SAME members may transfer better.
Offsets unchanged (post = probit(rank(blend)) + P5 non-blend column); no new members.
Inputs (release box-results-3, md5-pinned): box3_r170_X_c4 17a828f7 (val members, pool order), box3_P5_nonblend_va 0b9b8168,
  y = pool_r6_rg y_va, vincent_delayw_va 0cdf0336, butch_actw4d_fine_va bd621b61; d6: box3_r171_X_d6 0feebc2e (18 C6 members,
  11 NaN = held), box5_d6_rows dec258b6, box5_d6_y, offsets box1_f24n_sig0_d6 195073a9 (0.07) + magpie_d6_r102 90894ee8 (0.02)
  + wolf_w6b_d6 a9416101 (0.034) + box5_r95off_d6 f7b82c80 (1.0); FRESH d6 events = rows not in pool va_rowidx (31,165).
CONTROL (val) = R170's control: bag-16 Caruana-48 on random halves of the C4 train half (rng 10000 h + b), bag-mean counts w.
CONTROL (d6) = P5's shipped counts = bag-16 Caruana-48 on all C4 (rng 1000 + b; box3 REPRO: identical), on the 18 C6 members.
ARMS: (a) SHRINK l=0.3 toward uniform over S = {k : w_k >= 1}; (b) SQRT: sqrt(w_k) on S; (c) BAG-64 x Caruana-24 (own fit).
DECISION (declared): PASS iff d6 fresh delta > 0 with P >= 0.85 AND each val leg confirm mean >= -2e-5 AND standard select mean >= -3e-5.
  DL=<download dir> HSEED=0 NP=4 python box/bob_r177_reweight.py
"""
import hashlib, json, multiprocessing as mp, os, sys, time
import numpy as np
from scipy.stats import norm, rankdata

DL = os.environ.get("DL", "."); HSEED = int(os.environ.get("HSEED", 0)); NP = int(os.environ.get("NP", 4))
OUT = os.environ.get("OUT", DL); LAM = 0.3; THR = 1.0; NBAG_C = 16; STEPS_C = 48; NBAG_X = 64; STEPS_X = 24
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def pinned(name, want):
    p = f"{DL}/{name}"; got = md5(p); assert got == want, f"md5 {name} {got} != {want}"; return p
cols = json.load(open(f"{DL}/box3_r170_X_columns.json"))["columns"]
X = np.load(pinned("box3_r170_X_c4.npy", "17a828f7")).astype(np.float64); N, C = X.shape; E = N // 10; assert C == 29
Z = np.load(f"{DL}/p5in_adx__pool_rg__pool_r6_rg.npz"); y = Z["y_va"].astype(bool); assert len(y) == N
NB = np.load(pinned("box3_P5_nonblend_va.npy", "0b9b8168")).astype(np.float64)
DW = np.load(pinned("vincent_delayw_va.npy", "0cdf0336")).astype(np.float64); AW = np.load(pinned("butch_actw4d_fine_va.npy", "bd621b61")).astype(np.float64)

def wauc(yy, s, w=None):
    """AUC with ties = half credit (== sklearn), optional sample weights; one sort."""
    u, inv = np.unique(s, return_inverse=True)
    if w is None: w = np.ones(len(s))
    wn = np.bincount(inv, weights=w * (~yy), minlength=len(u)); wp = np.bincount(inv, weights=w * yy, minlength=len(u))
    cn = np.cumsum(wn) - wn
    return float(np.sum(wp * (cn + 0.5 * wn)) / (wn.sum() * wp.sum()))
def wblend(Xm, w): return sum(float(w[k]) * Xm[:, k] for k in range(Xm.shape[1]) if w[k]) / float(np.sum(w))
def caruana(Xm, yy, steps):
    """box3_r170_gate's greedy with replacement (first index on ties)."""
    cnt = np.zeros(Xm.shape[1]); cur = np.zeros(len(yy))
    for t in range(steps):
        k = max(range(Xm.shape[1]), key=lambda k: wauc(yy, (cur * t + Xm[:, k]) / (t + 1))); cnt[k] += 1; cur = (cur * t + Xm[:, k]) / (t + 1)
    return cnt
def evrows(mask_ev): return (np.flatnonzero(mask_ev)[:, None] * 10 + np.arange(10)).ravel()
rng = np.random.default_rng(HSEED); halves = []
for rep in range(2):
    h = rng.random(E) < 0.5; halves += [h, ~h]
ALL = 4
def fit(job):
    kind, h, b = job; r = np.random.default_rng((10_000 * h + b) if h != ALL else (1000 + b))
    tr = (halves[h] if h != ALL else np.ones(E, bool)) & (r.random(E) < 0.5); i = evrows(tr)
    return job, caruana(X[i], y[i], STEPS_C if kind == "ctl" else STEPS_X)
CACHE = f"{OUT}/bob_r177_fits_h{HSEED}.npz"; EXTRA = os.environ.get("EXTRA") == "1"   # record-only decomposition arms (post-hoc, 16:1x): bag-64x48, bag-16x24
out = {}
if os.path.exists(CACHE): out.update(np.load(CACHE, allow_pickle=True)["out"].item()); print("fits loaded from cache", CACHE, len(out), flush=True)
if os.environ.get("ALLCACHE"):   # the all-C4 fits (h = 4) do not depend on HSEED: reuse them from another seed's cache
    out.update({k: v for k, v in np.load(os.environ["ALLCACHE"], allow_pickle=True)["out"].item().items() if k[1] == ALL}); print("all-C4 fits reused", len(out), flush=True)
jobs = [("ctl", h, b) for h in range(5) for b in range(NBAG_X if EXTRA else NBAG_C)] + [("x", h, b) for h in range(5) for b in range(NBAG_X)]
jobs = [j for j in jobs if j not in out]
if jobs:
    t0 = time.time()
    with mp.get_context("fork").Pool(NP) as P:
        for n, (job, cnt) in enumerate(P.imap_unordered(fit, jobs, chunksize=1)):
            out[job] = cnt
            if n % 20 == 0: print(f"  fit {n + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    np.savez(CACHE, out=np.array(out, dtype=object)); print(f"fits done in {time.time() - t0:.0f}s -> {CACHE}", flush=True)
Wc = {h: np.mean([out[("ctl", h, b)] for b in range(NBAG_C)], 0) for h in range(5)}
Wx = {h: np.mean([out[("x", h, b)] for b in range(NBAG_X)], 0) for h in range(5)}
def shrink(w):
    S = w >= THR; u = np.where(S, 48.0 / S.sum(), 0.0); return (1 - LAM) * w + LAM * u
def sqrtw(w):
    S = w >= THR; v = np.where(S, np.sqrt(np.maximum(w, 0)), 0.0); return 48.0 * v / v.sum()
ARMS = {"a_shrink": lambda h: shrink(Wc[h]), "b_sqrt": lambda h: sqrtw(Wc[h]), "c_bag64x24": lambda h: 48.0 * Wx[h] / Wx[h].sum()}
if EXTRA:   # RECORD ONLY (not pre-registered): is (c)'s effect the bag count or the step count?
    Wd = {h: np.mean([out[("ctl", h, b)] for b in range(NBAG_X)], 0) for h in range(5)}; We = {h: np.mean([out[("x", h, b)] for b in range(NBAG_C)], 0) for h in range(5)}
    ARMS["d_bag64x48_RECORD"] = lambda h: Wd[h]; ARMS["e_bag16x24_RECORD"] = lambda h: 48.0 * We[h] / We[h].sum()
if os.environ.get("SKIP"): [ARMS.pop(a) for a in os.environ["SKIP"].split(",") if a in ARMS]
W = {("ctl", h): Wc[h] for h in range(5)}
for a, f in ARMS.items():
    for h in range(5): W[(a, h)] = f(h)
def show(w): return {cols[k]: round(float(w[k]), 2) for k in range(C) if w[k] > 0.005}
print("P5 counts (bag-16 Caruana-48 on all C4, = shipped by REPRO):", show(Wc[ALL]), flush=True)
for a in ARMS: print(f"all-C4 {a}:", show(W[(a, ALL)]), flush=True)
post = lambda w: norm.ppf(rankdata(wblend(X, w)) / (N + 1)) + NB
print(f"P5 in-sample val AUC (post form, all-C4 counts): {wauc(y, post(Wc[ALL])):.5f}  (shipped P5_va 0.81935)", flush=True)
S = {(a, h): post(W[(a, h)]) for a in ["ctl"] + list(ARMS) for h in range(4)}
def gmove(a, h): return 0.5 * float(np.abs(W[(a, h)] / W[(a, h)].sum() - W[("ctl", h)] / W[("ctl", h)].sum()).sum())
def boot_job(args):
    a, wt_name, seed, lo, hi = args; wt = {None: None, "DW": DW, "AW": AW}[wt_name]; rb = np.random.default_rng(seed); bs = []
    for it in range(hi):
        tot = 0.0; draws = []
        for h in (2, 3):
            e = np.flatnonzero(~halves[h]); draws.append(rb.choice(e, len(e)))
        if it < lo: continue
        for h, e in zip((2, 3), draws):
            i = (e[:, None] * 10 + np.arange(10)).ravel(); kw = None if wt is None else wt[i]
            tot += wauc(y[i], S[(a, h)][i], kw) - wauc(y[i], S[("ctl", h)][i], kw)
        bs.append(tot / 2)
    return bs
def leg(a, wt_name, tag, seed):
    wt = {None: None, "DW": DW, "AW": AW}[wt_name]; d = []
    for h in range(4):
        te = evrows(~halves[h]); kw = None if wt is None else wt[te]
        d.append(wauc(y[te], S[(a, h)][te], kw) - wauc(y[te], S[("ctl", h)][te], kw))
    B = 1000; chunks = [(a, wt_name, seed, lo, min(lo + B // NP, B)) for lo in range(0, B, B // NP)]   # same rng stream, split by index
    with mp.get_context("fork").Pool(NP) as P: bs = np.array(sum(P.map(boot_job, chunks), []))
    p, q = (bs > 0).mean(), np.percentile(bs, 10)
    print(f"R177 {a} {tag} seed {HSEED}: select [{d[0]*1e6:+.1f} {d[1]*1e6:+.1f}] confirm [{d[2]*1e6:+.1f} {d[3]*1e6:+.1f}]e-6 "
          f"confirm mean {np.mean(d[2:]):+.7f} select mean {np.mean(d[:2]):+.7f}; P {p:.3f} p10 {q:+.7f}", flush=True)
    return np.mean(d[2:]), np.mean(d[:2]), p
# ---- D6 leg
X6 = np.load(pinned("box3_r171_X_d6.npy", "0feebc2e")).astype(np.float64); N6 = len(X6); E6 = N6 // 10
rows = np.load(pinned("box5_d6_rows.npy", "dec258b6")); y6 = np.load(f"{DL}/box5_d6_y.npy").astype(bool); assert len(y6) == N6 == len(rows)
have = np.flatnonzero(~np.isnan(X6[:1000]).any(0)); assert len(have) == 18; X6d = X6[:, have]; assert np.isfinite(X6d).all()
off6 = sum(g * np.load(pinned(n, m)).astype(np.float64).ravel() for n, g, m in (("box1_f24n_sig0_d6.npy", 0.07, "195073a9"), ("magpie_d6_r102.npy", 0.02, "90894ee8"),
                                                                              ("wolf_w6b_d6.npy", 0.034, "a9416101"), ("box5_r95off_d6.npy", 1.0, "f7b82c80")))
fresh = ~np.isin(rows.reshape(-1, 10)[:, 0], Z["va_rowidx"]); assert int(fresh.sum()) == 31165
ev = np.flatnonzero(fresh); i0 = (ev[:, None] * 10 + np.arange(10)).ravel()
post6 = lambda w: norm.ppf(rankdata(wblend(X6d, w[have])) / (N6 + 1)) + off6
S6 = {a: post6(W[(a, ALL)]) for a in ["ctl"] + list(ARMS)}
print(f"d6 control (P5 counts, 18 members, fresh): AUC {wauc(y6[i0], S6['ctl'][i0]):.6f} (R171's P5-weights fresh AUC 0.844194); dropped weight share {W[('ctl', ALL)][[k for k in range(C) if k not in have]].sum() / 48:.3f}", flush=True)
def boot6(args):
    a, lo, hi = args; rb = np.random.default_rng(4); bs = []
    for it in range(hi):
        e = rb.choice(ev, len(ev))
        if it < lo: continue
        i = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(wauc(y6[i], S6[a][i]) - wauc(y6[i], S6["ctl"][i]))
    return bs
verdict = {}
for a in ARMS:
    print(f"==== ARM {a}: implied g (weight moved, all-C4) {gmove(a, ALL):.4f}, bar 2kg^2 {2 * 0.08 * gmove(a, ALL) ** 2:+.7f}; per half g {[round(gmove(a, h), 3) for h in range(4)]}", flush=True)
    cs, ss, ps = leg(a, None, "STANDARD", 1); cw, _, pw = leg(a, "DW", "DELAY-WEIGHTED", 2); ca, _, pa = leg(a, "AW", "ACTIVITY", 3)
    dd = wauc(y6[i0], S6[a][i0]) - wauc(y6[i0], S6["ctl"][i0])
    B = 1000
    with mp.get_context("fork").Pool(NP) as P: bs = np.array(sum(P.map(boot6, [(a, lo, min(lo + B // NP, B)) for lo in range(0, B, B // NP)]), []))
    p6 = (bs > 0).mean(); ok = dd > 0 and p6 >= 0.85 and min(cs, cw, ca) >= -2e-5 and ss >= -3e-5
    print(f"R177 {a} D6 fresh: delta {dd:+.7f} P {p6:.3f} p10 {np.percentile(bs, 10):+.7f}", flush=True)
    print(f"R177 {a} seed {HSEED} VERDICT: d6 {dd > 0 and p6 >= 0.85} val-tolerance {min(cs, cw, ca) >= -2e-5} select {ss >= -3e-5} -> {'PASS' if ok else 'FAIL'}", flush=True)
    verdict[a] = (ok, dd)
json.dump({"names": cols, "W": {f"{a}_{h}": W[(a, h)].tolist() for (a, h) in W}, "verdict": {a: [bool(v[0]), float(v[1])] for a, v in verdict.items()}}, open(f"{OUT}/bob_r177_weights_h{HSEED}.json", "w"), indent=1)
print("R177 summary:", {a: ("PASS" if v[0] else "FAIL", round(v[1] * 1e6, 1)) for a, v in verdict.items()}, flush=True)
