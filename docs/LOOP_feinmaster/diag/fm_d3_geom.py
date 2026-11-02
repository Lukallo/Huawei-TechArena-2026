#!/usr/bin/env python3
"""fm-discoverer round 3, D3a: NEW within-slate information in exposure space and the slate, as linear within-event-centred
residuals OVER A1 (probit(blend) + 0.03 cen(ex_cos_old) + 0.02 cen(ex_cos_B - old)); 4 user folds, noise control.
All features label-free: base impressions = train rows with event time < C4 (+ their timestamps and time bucket), the
event's own slate, warm-up history entries (h_ts < T0; as in A1). Item factors Fi = r5b_expo SVD (k = 24) of base + own slates.
  (1) exposure geometry beyond the cosine: dot product ex1_17, split cosines (dims 1-8 / 9-23), item factor norm, item factor 0,
      item log impressions (exposure uncertainty), slate rank of ex_cos, ex_cos x log(nimp) / x h_len gains;
  (2) slate composition: own-slate centrality cos(f_i, sum of the other 9), slate coherence x ex_cos;
  (3) recency-weighted exposure profile (tau = 12 h, 1 d, 2 d) minus the flat profile;
  (4) time-bucket / day-type specific exposure profile (impressions in the target's own tb / dt) minus the flat profile;
  (5) per-dimension products exd1..23 (23-param IRLS) and per-dim hinges (46-param).
~1.5 GB (svds 54,456 x 50,000), ~8 min.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import spearmanr
from fm_d3_common import *                       # noqa
from r5b_expo import _unit, first_event_mask, NU, NI

F32 = np.float32; C4 = T0 + 4 * DAY; K = 24
_z = np.load(f"{ROOT}/data/train.npz")
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "e_tb", "e_dt", "h_off", "h_item", "h_ts")}
y, ri, blend, s0 = load_a1(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri); uimp, hl = cv["uimp"], cv["hl"]
r_ts = T["e_ts"][T["r_ev"]]; m = r_ts < C4
base_u, base_i, base_ts = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64), r_ts[m]
base_tb, base_dt = T["e_tb"][T["r_ev"][m]], T["e_dt"][T["r_ev"][m]]
tgt_u, tgt_i, tgt_ts = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64), r_ts[ri]
tgt_ev = T["r_ev"][ri]; tgt_tb, tgt_dt = T["e_tb"][tgt_ev], T["e_dt"][tgt_ev]
fm = first_event_mask(tgt_u, tgt_ts); assert fm.all()
ev = tgt_ev.reshape(-1, 10)[:, 0]; ho = T["h_off"]
hidx = np.concatenate([np.arange(ho[e], ho[e + 1]) for e in ev])
hu = np.repeat(T["e_user"][ev].astype(np.int64), ho[ev + 1] - ho[ev]); hts = T["h_ts"][hidx]
assert (hts < C4).all(); keep = hts < T0; xu, xi = hu[keep], T["h_item"][hidx][keep].astype(np.int64)
say(f"base {len(base_u):,} rows; extras {len(xu):,}; targets {n:,}")

# item factors as in r5b_expo (old = production definition)
su = np.r_[base_u, tgt_u]; si = np.r_[base_i, tgt_i]
key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
_, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0)
o = np.argsort(-s); Fi = _unit(Vt[o].T * np.sqrt(s[o])).astype(F32); del M, Mn
say("svd")
nb = np.bincount(base_u, minlength=NU).astype(F32)
Pb = np.zeros((NU, K), F32); np.add.at(Pb, base_u, Fi[base_i])
fi = Fi[tgt_i]; own = fi.reshape(-1, 10, K).sum(1)
eu = (Pb[tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] + 10)[:, None]
cos = lambda a, b: (a * b).sum(1) / (np.linalg.norm(a, axis=1) + 1e-9) / (np.linalg.norm(b, axis=1) + 1e-9)
ex_cos = (eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)
zx = cen(ex_cos)
print(f"A1 AUC {AUC(y, s0):.5f} within {within_auc(s0, y):.5f}; blend {AUC(y, blend):.5f}")
G = Gate(y, s0, E)
res = {}
rng = np.random.default_rng(1)
res["noise"] = G.one(cen(rng.normal(size=n)), "control: noise", zx)
res["ex_cos"] = G.one(zx, "control: ex_cos (already in A1)", zx)

print("\n(1) exposure geometry beyond the cosine")
feats = {
    "ex1_17 dot": (eu[:, 1:17] * fi[:, 1:17]).sum(1),
    "cos dims 1-8": cos(eu[:, 1:9], fi[:, 1:9]),
    "cos dims 9-23": cos(eu[:, 9:], fi[:, 9:]),
    "item |f_i[1:]| (unit-vec share off factor 0)": np.linalg.norm(fi[:, 1:], axis=1),
    "item factor 0": fi[:, 0],
    "item log base impressions": np.log1p(np.bincount(base_i, minlength=NI))[tgt_i],
    "item log distinct base users": np.log1p(np.asarray(sp.csr_matrix((np.ones(len(Lu)), (Lu, Li)), shape=(NU, NI)).sum(0)).ravel())[tgt_i],
    "ex_cos slate rank (0..9)": ex_cos.reshape(-1, 10).argsort(1).argsort(1).ravel(),
    "ex_cos minus slate max": (ex_cos.reshape(-1, 10) - ex_cos.reshape(-1, 10).max(1, keepdims=True)).ravel(),
}
for k, v in feats.items():
    res[k] = G.one(cen(v), k, zx)
# gain modulation: cen(ex_cos) * (user-level covariate, centred over events)
for k, u in (("x log1p(u_imp)", np.log1p(uimp)), ("x h_len", hl), ("x |e_u[1:]|", np.linalg.norm(eu[:, 1:], axis=1))):
    uu = (u - u.mean()) / (u.std() + 1e-9)
    res["ex_cos " + k] = G.one(cen(zx * uu), "ex_cos " + k + " (per-user gain)", zx)

print("\n(2) slate composition")
other = np.repeat(own, 10, 0) - fi
cent = cos(fi[:, 1:], other[:, 1:])
res["slate centrality"] = G.one(cen(cent), "own-slate centrality cos(f_i, other 9)", zx)
# centrality of the base-only profile (own slate removed): is the own-slate part of e_u over/under-weighted?
eb = Pb[tgt_u] / np.maximum(nb[tgt_u], 1)[:, None]
cos_base = cos(eb[:, 1:], fi[:, 1:]) * (nb[tgt_u] > 0)
res["cos base-only"] = G.one(cen(cos_base), "cos(f_i, base-only profile)", zx)
slate_coh = np.repeat(np.linalg.norm(own[:, 1:], axis=1) / 10, 10)      # |mean f| over the slate: coherence
res["ex_cos x coherence"] = G.one(cen(zx * ((slate_coh - slate_coh.mean()) / slate_coh.std())), "ex_cos x slate coherence", zx)
res["cent x coherence"] = G.one(cen(cen(cent) * ((slate_coh - slate_coh.mean()) / slate_coh.std())), "centrality x slate coherence", zx)

print("\n(3) recency-weighted exposure profile minus flat (base impressions weighted exp(-(C4 - t)/tau))")
for tau_h in (12, 24, 48):
    w = np.exp(-(C4 - base_ts) / (tau_h * 3600.0)).astype(F32)
    Pw = np.zeros((NU, K), F32); np.add.at(Pw, base_u, Fi[base_i] * w[:, None])
    nw = np.bincount(base_u, weights=w, minlength=NU).astype(F32)
    ew = (Pw[tgt_u] + np.repeat(own, 10, 0)) / (nw[tgt_u] + 10)[:, None]
    cw = (ew[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(ew[:, 1:], axis=1) + 1e-9)
    res[f"recency tau {tau_h}h"] = G.one(cen(cw - ex_cos), f"recency tau={tau_h}h cos minus flat cos", zx)
    if tau_h == 24:
        res["recency tau 24h level"] = G.one(cen(cw), "recency tau=24h cos (level)", zx)

print("\n(4) time-bucket / day-type specific exposure profile minus flat")
for name, bb, tb in (("tb", base_tb, tgt_tb), ("dt", base_dt, tgt_dt)):
    nv = int(bb.max()) + 1
    Pt = np.zeros((nv, NU, K), F32); nt = np.zeros((nv, NU), F32)
    for v in range(nv):
        mv = bb == v
        np.add.at(Pt[v], base_u[mv], Fi[base_i[mv]]); nt[v] = np.bincount(base_u[mv], minlength=NU)
    et = (Pt[tb, tgt_u] + np.repeat(own, 10, 0)) / (nt[tb, tgt_u] + 10)[:, None]
    ct = (et[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(et[:, 1:], axis=1) + 1e-9)
    res[f"{name}-profile"] = G.one(cen(ct - ex_cos), f"{name}-specific profile cos minus flat", zx)
    # the complementary profile (other buckets only): does the SAME-bucket exposure carry more than the rest?
    eo = (Pb[tgt_u] - Pt[tb, tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] - nt[tb, tgt_u] + 10)[:, None]
    co = (eo[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eo[:, 1:], axis=1) + 1e-9)
    res[f"{name}-same-minus-other"] = G.one(cen(ct - co), f"{name} same-bucket cos minus other-bucket cos", zx)
    del Pt

print("\n(5) per-dimension products / hinges, IRLS logistic over A1 (lam 100)")
Zd = np.column_stack([cen(eu[:, j] * fi[:, j]) for j in range(1, K)])
res["exd 1-23"] = G.multi(Zd, "exd1..23 (23 params)")
res["exd 1-23 noise"] = G.multi(np.column_stack([cen(rng.normal(size=n)) for _ in range(23)]), "control: 23 noise columns")
Zh = np.column_stack([cen(np.maximum(eu[:, j] * fi[:, j], 0)) for j in range(1, K)] + [cen(np.maximum(-eu[:, j] * fi[:, j], 0)) for j in range(1, K)])
res["hinge"] = G.multi(Zh, "per-dim hinges +/- (46 params)")
Zs = np.column_stack([cen(np.sign(eu[:, j]) * fi[:, j]) for j in range(1, K)])
res["signed"] = G.multi(Zs, "sign(e_j) * f_j (23 params)")

print("\nsummary (held-out delta over A1, 4 user folds):")
for k, v in sorted(res.items(), key=lambda kv: -kv[1][0].mean()):
    print(f"  {v[0].mean():+.6f} ({(v[0] > 0).sum()}/4) {k}")
best = max((k for k in res if "noise" not in k and "control" not in k and k != "ex_cos"), key=lambda k: res[k][0].mean())
oof = res[best][2]
print(f"\nbest {best}: cohort row AUC / within, A1 -> A1+best")
for c, mm in coh.items():
    print(f"  {c:10s} {AUC(y[mm], s0[mm]):.5f}/{within_auc(s0, y, mm):.5f} -> {AUC(y[mm], oof[mm]):.5f}/{within_auc(oof, y, mm):.5f}")
np.save(f"{ROOT}/data/fm_d3_geom_best_va.npy", oof)
say("done")
