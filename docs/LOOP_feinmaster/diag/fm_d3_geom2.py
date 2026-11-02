#!/usr/bin/env python3
"""fm-discoverer round 3, D3c: follow-up of fm_d3_geom.py (which died at the day-type profile: all pre-C4 base rows have
e_dt = 0, so a day-type exposure profile does not exist on the val split; the rest of (4) and all of (5) are re-run here).
Focus: the recency-weighted exposure profile, the only column that moved over A1 in D3a (tau 48 h +0.000033 3/4).
  (3') recency sweep: weights exp(-age/tau), age measured from the cutoff C4 (tau 48 h, 96 h, 168 h) and from the target
       event time (tau 24, 48, 96, 168 h); recency applied to the history-augmented profile B as in A1; two-column IRLS
       [recent-minus-flat, flat]; the mirror column (old-minus-flat, age > 48 h) to show it is recency, not a re-weighting;
       cohort breakdown of the best;
  (4') tb profile re-run (nv over base and targets);
  (5') per-dim products / hinges / signs, IRLS over A1.
~1.9 GB, ~6 min.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from fm_d3_common import *                       # noqa
from r5b_expo import _unit, first_event_mask, NU, NI

F32 = np.float32; C4 = T0 + 4 * DAY; K = 24
_z = np.load(f"{ROOT}/data/train.npz")
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "e_tb", "h_off", "h_item", "h_ts")}
y, ri, blend, s0 = load_a1(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri); uimp, hl, dh = cv["uimp"], cv["hl"], cv["dh"]
r_ts = T["e_ts"][T["r_ev"]]; m = r_ts < C4
base_u, base_i, base_ts = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64), r_ts[m]
base_tb = T["e_tb"][T["r_ev"][m]].astype(np.int64)
tgt_u, tgt_i, tgt_ts = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64), r_ts[ri]
tgt_ev = T["r_ev"][ri]; tgt_tb = T["e_tb"][tgt_ev].astype(np.int64)
fm = first_event_mask(tgt_u, tgt_ts); assert fm.all()
ev = tgt_ev.reshape(-1, 10)[:, 0]; ho = T["h_off"]
hidx = np.concatenate([np.arange(ho[e], ho[e + 1]) for e in ev])
hu = np.repeat(T["e_user"][ev].astype(np.int64), ho[ev + 1] - ho[ev]); hts_all = T["h_ts"][hidx]
assert (hts_all < C4).all(); keep = hts_all < T0
xu, xi, xts = hu[keep], T["h_item"][hidx][keep].astype(np.int64), hts_all[keep]
say(f"base {len(base_u):,} rows; extras {len(xu):,}; targets {n:,}; base age range {(C4 - base_ts.min()) / 3600:.0f} h")


def factors(su, si):
    key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
    _, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0)
    o = np.argsort(-s); return _unit(Vt[o].T * np.sqrt(s[o])).astype(F32)


Fi = factors(np.r_[base_u, tgt_u], np.r_[base_i, tgt_i]); say("svd old")
FiB = factors(np.r_[base_u, tgt_u, xu], np.r_[base_i, tgt_i, xi]); say("svd B")


def prof_cos(F, bu, bi, w):
    """cos(f_i, weighted profile + own slate) for weights w on the base pairs (bu, bi)."""
    P = np.zeros((NU, K), F32); np.add.at(P, bu, F[bi] * w[:, None].astype(F32))
    nw = np.bincount(bu, weights=w, minlength=NU).astype(F32)
    fi = F[tgt_i]; own = fi.reshape(-1, 10, K).sum(1)
    e = (P[tgt_u] + np.repeat(own, 10, 0)) / (nw[tgt_u] + 10)[:, None]
    return (e[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(e[:, 1:], axis=1) + 1e-9)


ones = np.ones(len(base_u))
cos_flat = prof_cos(Fi, base_u, base_i, ones)
cosB_flat = prof_cos(FiB, np.r_[base_u, xu], np.r_[base_i, xi], np.ones(len(base_u) + len(xu)))
zx = cen(cos_flat)
print(f"A1 AUC {AUC(y, s0):.5f} within {within_auc(s0, y):.5f}")
G = Gate(y, s0, E); res = {}; rng = np.random.default_rng(1)
res["noise"] = G.one(cen(rng.normal(size=n)), "control: noise", zx)
res["A1 diff term"] = G.one(cen(cosB_flat - cos_flat), "control: A1's B-minus-old term (in A1)", zx)

print("\n(3') recency sweep, age from the cutoff C4")
age_c = (C4 - base_ts) / 3600.0
for tau in (48, 96, 168):
    c = prof_cos(Fi, base_u, base_i, np.exp(-age_c / tau))
    res[f"rec C4 tau {tau}"] = G.one(cen(c - cos_flat), f"recency(C4) tau={tau}h minus flat", zx)
    if tau == 48:
        rec48 = c
print("  mirror: OLD-only profile (age > 48 h) minus flat, and recent-only (age <= 48 h) minus flat")
res["old-only"] = G.one(cen(prof_cos(Fi, base_u, base_i, (age_c > 48).astype(float)) - cos_flat), "old-only (age > 48 h) minus flat", zx)
res["recent-only"] = G.one(cen(prof_cos(Fi, base_u, base_i, (age_c <= 48).astype(float)) - cos_flat), "recent-only (age <= 48 h) minus flat", zx)
print("  age from the TARGET event time (the quantity available at prediction time; eval delays run to 168 h)")
# per-row weight depends on the target: profile must be built per target event -> use user-level since one event per user
tuser_ts = np.zeros(NU, np.int64); tuser_ts[tgt_u] = tgt_ts
is_t = tuser_ts[base_u] > 0                                   # base rows of pool users only (others never reach a target)
age_t = np.where(is_t, (tuser_ts[base_u] - base_ts) / 3600.0, 1e9)
assert (age_t[is_t] > 0).all()
for tau in (24, 48, 96, 168):
    c = prof_cos(Fi, base_u, base_i, np.exp(-age_t / tau))
    res[f"rec tgt tau {tau}"] = G.one(cen(c - cos_flat), f"recency(target) tau={tau}h minus flat", zx)
    if tau == 48:
        rec48t = c
print("  recency on the history-augmented profile B (extras aged by h_ts; A1's production profile)")
ageB = np.r_[age_c, (C4 - xts) / 3600.0]
for tau in (48, 168):
    c = prof_cos(FiB, np.r_[base_u, xu], np.r_[base_i, xi], np.exp(-ageB / tau))
    res[f"rec B tau {tau}"] = G.one(cen(c - cosB_flat), f"recency(C4) on B tau={tau}h minus flat B", zx)
print("  two-column IRLS [recency48 - flat, flat] and [recency48(target) - flat, recency48(C4) - flat]")
res["irls rec+flat"] = G.multi(np.column_stack([cen(rec48 - cos_flat), zx]), "IRLS [rec48(C4)-flat, flat]", lam=100)
res["irls rec t+c"] = G.multi(np.column_stack([cen(rec48t - cos_flat), cen(rec48 - cos_flat)]), "IRLS [rec48(tgt)-flat, rec48(C4)-flat]", lam=100)
print("  standalone within AUC: flat / rec48(C4) / rec48(target), all and by cohort")
for c_, mm in coh.items():
    print(f"     {c_:10s} {within_auc(cos_flat, y, mm):.4f} / {within_auc(rec48, y, mm):.4f} / {within_auc(rec48t, y, mm):.4f}")
print("  by delay bin (within AUC of rec48(tgt) - flat as a residual, g fixed 0.015): delta vs A1")
dbin = np.searchsorted([12, 24, 48], dh, side="right"); zr = cen(rec48t - cos_flat)
for b, lab in enumerate(("0-12 h", "12-24 h", "24-48 h", "48-72 h")):
    mm = dbin == b
    print(f"     delay {lab:8s} events {mm.sum() // 10:6d}  AUC {AUC(y[mm], s0[mm]):.5f} -> {AUC(y[mm], s0[mm] + 0.015 * zr[mm]):.5f}  within {within_auc(s0, y, mm):.4f} -> {within_auc(s0 + 0.015 * zr, y, mm):.4f}")

print("\n(4') time-bucket-specific exposure profile minus flat")
nv = int(max(base_tb.max(), tgt_tb.max())) + 1
Pt = np.zeros((nv, NU, K), F32); nt = np.zeros((nv, NU), F32)
for v in range(nv):
    mv = base_tb == v
    np.add.at(Pt[v], base_u[mv], Fi[base_i[mv]]); nt[v] = np.bincount(base_u[mv], minlength=NU)
fi = Fi[tgt_i]; own = fi.reshape(-1, 10, K).sum(1)
et = (Pt[tgt_tb, tgt_u] + np.repeat(own, 10, 0)) / (nt[tgt_tb, tgt_u] + 10)[:, None]
ct = (et[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(et[:, 1:], axis=1) + 1e-9)
res["tb profile"] = G.one(cen(ct - cos_flat), "tb-specific profile cos minus flat", zx)
del Pt

print("\n(5') per-dimension products / hinges, IRLS logistic over A1 (lam 100)")
nb = np.bincount(base_u, minlength=NU).astype(F32); Pb = np.zeros((NU, K), F32); np.add.at(Pb, base_u, Fi[base_i])
eu = (Pb[tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] + 10)[:, None]
Zd = np.column_stack([cen(eu[:, j] * fi[:, j]) for j in range(1, K)])
res["exd 1-23"] = G.multi(Zd, "exd1..23 (23 params)")
res["exd noise"] = G.multi(np.column_stack([cen(rng.normal(size=n)) for _ in range(23)]), "control: 23 noise columns")
Zh = np.column_stack([cen(np.maximum(eu[:, j] * fi[:, j], 0)) for j in range(1, K)] + [cen(np.maximum(-eu[:, j] * fi[:, j], 0)) for j in range(1, K)])
res["hinge"] = G.multi(Zh, "per-dim hinges +/- (46 params)")
res["signed"] = G.multi(np.column_stack([cen(np.sign(eu[:, j]) * fi[:, j]) for j in range(1, K)]), "sign(e_j) * f_j (23 params)")
res["exd + rec"] = G.multi(np.column_stack([Zd, cen(rec48t - cos_flat)]), "exd1..23 + rec48(tgt)-flat (24 params)")

print("\nsummary (held-out delta over A1, 4 user folds):")
for k, v in sorted(res.items(), key=lambda kv: -kv[1][0].mean()):
    print(f"  {v[0].mean():+.6f} ({(v[0] > 0).sum()}/4) {k}")
best = max((k for k in res if "noise" not in k and "A1 diff" not in k), key=lambda k: res[k][0].mean())
oof = res[best][2]
print(f"\nbest {best}: cohort row AUC / within, A1 -> A1+best")
for c_, mm in coh.items():
    print(f"  {c_:10s} {AUC(y[mm], s0[mm]):.5f}/{within_auc(s0, y, mm):.5f} -> {AUC(y[mm], oof[mm]):.5f}/{within_auc(oof, y, mm):.5f}")
np.save(f"{ROOT}/data/fm_d3_geom2_best_va.npy", oof)
say("done")
