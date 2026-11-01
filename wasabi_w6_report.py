#!/usr/bin/env python3
"""loop-wasabi W6 level (b) report: paired comparison of (vector file, context power p) arms vs the FIRST arm.
  VAL_DAY=4 K_SVD=24 python wasabi_w6_report.py V0.npy:1 V1.npy:0.5 ...
(shared scorer/definitions below are copied from wasabi_w6_ctx.py)

level (a): duplicate-click weighting in the USER CONTEXT only, item vectors fixed.

An item clicked k times before the cutoff gets weight k in production (get_ft_log sums duplicates; sphere_fit's q_e
and its within() scorer are plain means over the logged clicks). Arms: weight k^p for p in {1 (prod), 0.5, 0}.

  VAL_DAY=4 K_SVD=24 python wasabi_w6_ctx.py [V_FILE ...]

Vector bases (fixed): the warm ft vectors data/ft_c<c>_k24_r0.4_c0.35_e8_w0.5s1t0.npz projected to the 8-sphere
exactly as sphere_fit.py does (the sphere fit's start), and any extra .npy files given (e.g. the prod sphere fit).
Queries on the VAL_DAY first events with a click (sphere_fit.py's vev):
  Rocchio  = weighted mean of clicked vectors in the pre-cutoff log - 0.8 * ns/(ns+50) * mean skipped (skips unweighted)
  rocchio0 = same without the skip term
  meanhist = weighted mean over the event's visible last-20 history (k = multiplicity within that window)
Within-event AUC over all 10 candidates, and over non-repeat candidates only (candidates not in the visible history;
events whose click is a repeat are dropped there). Paired bootstrap over events (B=1000) of arm - prod.
Leak: labels/clicks strictly before c; the event's own visible history and slate.
"""
import os
import sys
import time

import numpy as np

import pipeline as P

t0 = time.time()
say = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
vd = int(os.environ.get("VAL_DAY", 4)); c = P.T0 + vd * P.DAY
KS = int(os.environ.get("K_SVD", 24)); ROWC = f"r{P.SVD_ROW}_c{P.SVD_COL}"
NI, NU, T = P.NI, P.NU, P.T
PS = (1.0, 0.5, 0.0); B = 1000

ftf = f"{P.DATA}/ft_c{c}_k{KS}_{ROWC}_e8_w0.5s1t0.npz"
V0 = np.load(ftf)["V"]; Vc = V0 - V0.mean(0)
V0 = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T
V0 = (V0 / (np.linalg.norm(V0, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
ARMS = [(a.rsplit(":", 1)[0], float(a.rsplit(":", 1)[1])) for a in sys.argv[1:]]
bases = {f: np.load(f).astype(np.float32) for f, _ in ARMS}
say(f"bases: {list(bases)} (ft {ftf})")

# pre-cutoff click log -> (u, i, k)
pre = P.L_ts < c
key = P.L_u[pre].astype(np.int64) * NI + P.L_i[pre]
uk, kc = np.unique(key, return_counts=True)
pu, pi_ = (uk // NI).astype(np.int64), (uk % NI).astype(np.int64)
say(f"pre-c clicks {pre.sum():,}, pairs {len(uk):,}, clicks in k>1 pairs {kc[kc > 1].sum() / kc.sum():.3f}")

o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10).astype(np.int64); yev = T["r_click"][o].reshape(-1, 10)
eu = T["e_user"].astype(np.int64); ets = T["e_ts"]
pre_ev = np.flatnonzero(ets < c); sk_m = yev[pre_ev] == 0
su = np.repeat(eu[pre_ev], 10).reshape(-1, 10)[sk_m]; si = cand[pre_ev][sk_m]
nsk = np.bincount(su, minlength=NU).astype(np.float64)
has = yev.max(1) > 0
vevs = P.first_events(c, P.T0 + 7 * P.DAY); vev = vevs[has[vevs]]
U = eu[vev]; Cv = cand[vev]; Yv = yev[vev] == 1
Hv, _, _ = P.padded_hist(T, vev); hm = Hv >= 0
rep = (Hv[:, None, :] == Cv[:, :, None]).any(2)
say(f"val events with a click: {len(vev):,}; click is a repeat in {rep[Yv].mean():.3f}; "
    f"history windows with a duplicate {np.mean([len(set(h[h >= 0])) < (h >= 0).sum() for h in Hv]):.3f}")
# multiplicity of each history slot within the event's window
mult = (Hv[:, :, None] == Hv[:, None, :]).sum(2) * hm


def within(s):
    s = s + 1e-9 * np.random.default_rng(0).random(s.shape)
    sc = s[Yv][:, None]; return ((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9


nr_ev = ~(rep & Yv).any(1)   # events whose click is not a repeat


def within_nr(s):
    """Within over non-repeat candidates only, on events whose click is non-repeat (NaN elsewhere)."""
    s = s + 1e-9 * np.random.default_rng(0).random(s.shape)
    sc = s[Yv][:, None]; neg = ~rep & ~Yv
    w = (((s < sc) & neg).sum(1) + 0.5 * ((s == sc) & neg).sum(1)) / np.maximum(neg.sum(1), 1)
    w = w.astype(np.float64); w[~nr_ev | (neg.sum(1) == 0)] = np.nan
    return w


rng = np.random.default_rng(0); IX = rng.integers(0, len(vev), (B, len(vev)))
res = {}
for f, p in ARMS:
    V = bases[f].astype(np.float64)
    S = np.zeros((NU, V.shape[1])); np.add.at(S, su, V[si]); S /= np.maximum(nsk, 1)[:, None]
    skip = (nsk / (nsk + 50))[:, None] * S
    w = kc.astype(np.float64) ** p
    Q = np.zeros((NU, V.shape[1])); np.add.at(Q, pu, w[:, None] * V[pi_])
    Q /= np.maximum(np.bincount(pu, weights=w, minlength=NU), 1e-12)[:, None]
    wh = np.where(hm, np.maximum(mult, 1).astype(np.float64) ** (p - 1), 0.0)
    qh = (V[Hv.clip(0)] * wh[..., None]).sum(1) / np.maximum(wh.sum(1), 1e-12)[:, None]
    for qn, q in (("rocchio", Q[U] - 0.8 * skip[U]), ("rocchio0", Q[U]), ("meanhist", qh)):
        s = np.einsum("bd,bkd->bk", q, V[Cv]); res[(f, p, qn)] = (within(s), within_nr(s))
f0, p0 = ARMS[0]
for qn in ("rocchio", "rocchio0", "meanhist"):
    a0, n0 = res[(f0, p0, qn)]
    say(f"{qn:9s} REF {os.path.basename(f0)} p={p0:g}: all {a0.mean():.5f} nonrep {np.nanmean(n0):.5f}")
    for f, p in ARMS[1:]:
        a1, n1 = res[(f, p, qn)]
        d = a1 - a0; bd = d[IX].mean(1); lo, hi = np.percentile(bd, [2.5, 97.5])
        dn = np.nan_to_num(n1 - n0); okn = ~np.isnan(n1 - n0)
        bdn = np.array([dn[ix].sum() / okn[ix].sum() for ix in IX]); lon, hin = np.percentile(bdn, [2.5, 97.5])
        say(f"{qn:9s}   {os.path.basename(f):34s} p={p:g}: all {a1.mean():.5f} d {d.mean():+.5f} [{lo:+.5f},{hi:+.5f}] "
            f"nonrep d {np.nanmean(n1 - n0):+.5f} [{lon:+.5f},{hin:+.5f}]")
