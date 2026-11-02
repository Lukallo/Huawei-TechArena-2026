#!/usr/bin/env python3
"""fm-discoverer round 3, D3b: given-at-prediction-time CONTEXT as within-slate information, linear within-event-centred
residuals OVER A1 (data/fm_exporesid_va.npy), 4 user folds, noise control. Pre-cutoff labels are allowed here (strictly
before C4); val labels only through the cross-fit g.
  (1) item x time bucket / day type: smoothed log-odds deviation of the item's pre-C4 CTR in the target's tb / dt from its
      overall pre-C4 CTR (the slate is scored at a known time; is the item's appeal time-dependent?);
  (2) item trend / age: pre-C4 CTR in the last 24 h minus overall; impression share last 24 h vs overall; log age since the
      item's first base impression; log hours since its last base impression;
  (3) repeat exposure: log1p prior impressions of (user, item) pre-C4; prior click flag (pre-C4 label or warm-up history);
  (4) row position inside the event (sanity: the README says row order carries nothing);
  (5) exposure-space profiles split by pre-C4 label: cos(f_i, clicked-exposure profile) and cos(f_i, skipped-exposure
      profile) minus the flat ex_cos (does the recommender steer exposure toward what the user clicked?);
  (6) taste-space slate centrality: click-SVD (pre-C4 clicks + warm-up history, k = 9, factor 0 dropped) cos(v_i, other 9).
~1.5 GB (one svds k = 24 as in A1), ~6 min.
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
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "e_tb", "e_dt", "h_off", "h_item", "h_ts")}
y, ri, blend, s0 = load_a1(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri); uimp, hl = cv["uimp"], cv["hl"]
r_ts = T["e_ts"][T["r_ev"]]; m = r_ts < C4
base_u, base_i, base_ts = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64), r_ts[m]
base_y = T["r_click"][m].astype(np.int64)
base_tb, base_dt = T["e_tb"][T["r_ev"][m]].astype(np.int64), T["e_dt"][T["r_ev"][m]].astype(np.int64)
tgt_u, tgt_i, tgt_ts = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64), r_ts[ri]
tgt_ev = T["r_ev"][ri]; tgt_tb, tgt_dt = T["e_tb"][tgt_ev].astype(np.int64), T["e_dt"][tgt_ev].astype(np.int64)
fm = first_event_mask(tgt_u, tgt_ts); assert fm.all()
ev = tgt_ev.reshape(-1, 10)[:, 0]; ho = T["h_off"]
hidx = np.concatenate([np.arange(ho[e], ho[e + 1]) for e in ev])
hu = np.repeat(T["e_user"][ev].astype(np.int64), ho[ev + 1] - ho[ev]); hts = T["h_ts"][hidx]
assert (hts < C4).all(); keep = hts < T0; xu, xi = hu[keep], T["h_item"][hidx][keep].astype(np.int64)
say(f"base {len(base_u):,} rows ({base_y.mean():.4f} CTR); extras {len(xu):,}; targets {n:,}")
G = Gate(y, s0, E); res = {}; rng = np.random.default_rng(1)
print(f"A1 AUC {AUC(y, s0):.5f} within {within_auc(s0, y):.5f}")
res["noise"] = G.one(cen(rng.normal(size=n)), "control: noise")

ctr0 = base_y.mean()
imp_i = np.bincount(base_i, minlength=NI).astype(np.float64); clk_i = np.bincount(base_i, weights=base_y, minlength=NI)
PRI = 50.0
ctr_i = (clk_i + PRI * ctr0) / (imp_i + PRI)
lo = lambda p: np.log(p / (1 - p))

print("\n(1) item x time bucket / day type (pre-C4 labels, Beta prior 50 toward the item's own CTR)")
for name, bb, tb in (("tb", base_tb, tgt_tb), ("dt", base_dt, tgt_dt)):
    if bb.max() == 0 and tb.max() > 0:
        print(f"     {name}: all pre-C4 base rows have {name} = 0 (targets {name} = 1 share {(tb > 0).mean():.3f}): no item x {name} estimate exists on the val split; skipped")
        continue
    nv = int(max(bb.max(), tb.max())) + 1
    impv = np.zeros((nv, NI)); clkv = np.zeros((nv, NI))
    for v in range(nv):
        mv = bb == v
        impv[v] = np.bincount(base_i[mv], minlength=NI); clkv[v] = np.bincount(base_i[mv], weights=base_y[mv], minlength=NI)
    ctrv = (clkv + PRI * ctr_i[None]) / (impv + PRI)
    dev = lo(ctrv[tb, tgt_i]) - lo(ctr_i[tgt_i])
    res[f"item x {name}"] = G.one(cen(dev), f"item x {name} CTR log-odds deviation")
    # raw marginal rate of the bucket over all items as a check of the time effect itself
    print(f"     marginal pre-C4 CTR by {name}: " + " ".join(f"{v}:{clkv[v].sum() / max(impv[v].sum(), 1):.4f}" for v in range(nv)))
res["item CTR"] = G.one(cen(lo(ctr_i[tgt_i])), "control: item CTR (smoothed, log-odds)")

print("\n(2) item trend / age")
rec = base_ts >= C4 - DAY
imp_r = np.bincount(base_i[rec], minlength=NI).astype(np.float64); clk_r = np.bincount(base_i[rec], weights=base_y[rec], minlength=NI)
ctr_r = (clk_r + PRI * ctr_i) / (imp_r + PRI)
res["item CTR 24h trend"] = G.one(cen(lo(ctr_r[tgt_i]) - lo(ctr_i[tgt_i])), "item CTR last 24 h minus overall")
share_r = (imp_r + 1) / (imp_r.sum() + NI); share_a = (imp_i + 1) / (imp_i.sum() + NI)
res["item imp share trend"] = G.one(cen(np.log(share_r / share_a)[tgt_i]), "item impression share last 24 h vs overall")
first_ts = np.full(NI, C4, np.int64); np.minimum.at(first_ts, base_i, base_ts)
last_ts = np.full(NI, T0, np.int64); np.maximum.at(last_ts, base_i, base_ts)
res["item age"] = G.one(cen(np.log1p((C4 - first_ts[tgt_i]) / 3600)), "item log age since first impression")
res["item staleness"] = G.one(cen(np.log1p((C4 - last_ts[tgt_i]) / 3600)), "item log hours since last impression")
# history-item age: how old the user's newest history item is x item age (fresh users see fresh items?)
# (event-level covariate x item-level column)
hmax = np.full(len(ev), T0 - 14 * DAY, np.int64); np.maximum.at(hmax, np.repeat(np.arange(len(ev)), ho[ev + 1] - ho[ev]), hts)
hage = np.repeat(np.log1p((C4 - hmax) / 3600), 10); hage = (hage - hage.mean()) / hage.std()
res["item age x hist age"] = G.one(cen(cen(np.log1p((C4 - first_ts[tgt_i]) / 3600)) * hage), "item age x user history age")

print("\n(3) repeat exposure (pre-C4 impressions / labels of the (user, item) pair, warm-up history)")
pk = np.unique(base_u * NI + base_i, return_counts=True)
tk = tgt_u * NI + tgt_i
pos = np.searchsorted(pk[0], tk); pos = np.minimum(pos, len(pk[0]) - 1); hit = pk[0][pos] == tk
nprior = np.where(hit, pk[1][pos], 0)
ck = np.unique((base_u * NI + base_i)[base_y == 1]); ck = np.union1d(ck, xu * NI + xi)
pclick = np.isin(tk, ck).astype(np.float64)
print(f"     rows with prior impressions {hit.mean():.4f}, prior clicks {pclick.mean():.4f}")
res["prior imps"] = G.one(cen(np.log1p(nprior)), "log1p prior impressions of (user, item)")
res["prior click"] = G.one(cen(pclick), "prior click flag of (user, item)")
res["prior shown no click"] = G.one(cen((nprior > 0) & (pclick == 0)), "shown before, never clicked")

print("\n(4) row position inside the event")
res["row position"] = G.one(cen(np.tile(np.arange(10.0), E)), "row position 0..9")

print("\n(5) exposure profiles split by pre-C4 label (same item factors as A1's old ex_cos)")
su = np.r_[base_u, tgt_u]; si = np.r_[base_i, tgt_i]
key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
_, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0)
o = np.argsort(-s); Fi = _unit(Vt[o].T * np.sqrt(s[o])).astype(F32); del M, Mn
say("svd")
fi = Fi[tgt_i]; own = fi.reshape(-1, 10, K).sum(1)
nb = np.bincount(base_u, minlength=NU).astype(F32); Pb = np.zeros((NU, K), F32); np.add.at(Pb, base_u, Fi[base_i])
eu = (Pb[tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] + 10)[:, None]
ex_cos = (eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9); zx = cen(ex_cos)
cosf = lambda e: (e[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(e[:, 1:], axis=1) + 1e-9)
for name, mm in (("clicked", base_y == 1), ("skipped", base_y == 0)):
    nn = np.bincount(base_u[mm], minlength=NU).astype(F32); P = np.zeros((NU, K), F32); np.add.at(P, base_u[mm], Fi[base_i[mm]])
    if name == "clicked":                           # add warm-up history clicks (given at prediction time)
        np.add.at(P, xu, Fi[xi]); nn += np.bincount(xu, minlength=NU).astype(F32)
    e = (P[tgt_u] + np.repeat(own, 10, 0)) / (nn[tgt_u] + 10)[:, None]
    res[f"{name}-exposure cos"] = G.one(cen(cosf(e) - ex_cos), f"cos(f_i, {name}-exposure profile) minus ex_cos", zx)
    res[f"{name}-exposure cos level"] = G.one(cen(cosf(e)), f"cos(f_i, {name}-exposure profile) level", zx)
# contrast clicked vs skipped exposure directions
nc = np.bincount(base_u[base_y == 1], minlength=NU).astype(F32) + np.bincount(xu, minlength=NU)
Pc = np.zeros((NU, K), F32); np.add.at(Pc, base_u[base_y == 1], Fi[base_i[base_y == 1]]); np.add.at(Pc, xu, Fi[xi])
ns = np.bincount(base_u[base_y == 0], minlength=NU).astype(F32); Ps = np.zeros((NU, K), F32); np.add.at(Ps, base_u[base_y == 0], Fi[base_i[base_y == 0]])
dvec = Pc[tgt_u] / np.maximum(nc[tgt_u], 1)[:, None] - Ps[tgt_u] / np.maximum(ns[tgt_u], 1)[:, None]
res["click-minus-skip exposure dir"] = G.one(cen(cosf(dvec) * (nc[tgt_u] > 0) * (ns[tgt_u] > 0)), "cos(f_i, clicked-exposure minus skipped-exposure)", zx)
del Pb, Pc, Ps

print("\n(6) taste-space slate centrality (pre-C4 click SVD, k = 9, factor 0 dropped)")
cu = np.r_[base_u[base_y == 1], xu]; ci = np.r_[base_i[base_y == 1], xi]
key = np.unique(cu * NI + ci); Lu, Li = key // NI, key % NI
Mc = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
r = np.asarray(Mc.sum(1)).ravel(); cc = np.asarray(Mc.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ Mc @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
_, s, Vt = svds(Mn.astype(np.float64), k=9, random_state=0); o = np.argsort(-s)
Vi = _unit(Vt[o].T[:, 1:]).astype(F32); del Mc, Mn
vi = Vi[tgt_i]; vown = vi.reshape(-1, 10, 8).sum(1); vo = np.repeat(vown, 10, 0) - vi
tcent = (vi * vo).sum(1) / (np.linalg.norm(vo, axis=1) + 1e-9)
res["taste slate centrality"] = G.one(cen(tcent), "taste-space slate centrality cos(v_i, other 9)", zx)
res["taste slate centrality x cold"] = G.one(cen(tcent) * np.repeat(hl.reshape(-1, 10)[:, 0] <= 4, 10), "taste slate centrality, h_len <= 4 rows only", zx)
# taste-space history mean cosine (the production taste signal; control for what the pool already carries)
Ph = np.zeros((NU, 8), F32); np.add.at(Ph, xu, Vi[xi]); nh = np.bincount(xu, minlength=NU).astype(F32)
Pc8 = np.zeros((NU, 8), F32); np.add.at(Pc8, base_u[base_y == 1], Vi[base_i[base_y == 1]]); nc8 = np.bincount(base_u[base_y == 1], minlength=NU).astype(F32)
tu = (Ph[tgt_u] + Pc8[tgt_u]) / np.maximum(nh[tgt_u] + nc8[tgt_u], 1)[:, None]
res["taste history cos"] = G.one(cen((tu * vi).sum(1) / (np.linalg.norm(tu, axis=1) + 1e-9)), "control: taste cos(v_i, clicked mean)", zx)

print("\nsummary (held-out delta over A1, 4 user folds):")
for k, v in sorted(res.items(), key=lambda kv: -kv[1][0].mean()):
    print(f"  {v[0].mean():+.6f} ({(v[0] > 0).sum()}/4) {k}")
best = max((k for k in res if "noise" not in k and not k.startswith("control") and k not in ("item CTR", "taste history cos")), key=lambda k: res[k][0].mean())
oof = res[best][2]
print(f"\nbest {best}: cohort row AUC / within, A1 -> A1+best")
for c, mm in coh.items():
    print(f"  {c:10s} {AUC(y[mm], s0[mm]):.5f}/{within_auc(s0, y, mm):.5f} -> {AUC(y[mm], oof[mm]):.5f}/{within_auc(oof, y, mm):.5f}")
np.save(f"{ROOT}/data/fm_d3_ctx_best_va.npy", oof)
say("done")
