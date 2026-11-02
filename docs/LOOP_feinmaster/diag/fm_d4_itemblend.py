#!/usr/bin/env python3
"""fm-discoverer round 4, D4f: item-evidence-dependent mixing over A1.  fm_d4_items.out: rows whose item has < 5 pre-cutoff
clicks are 41% of val rows but 19% of eval rows (the item base is 4 days on val, 7 days on eval), so the val gate weights
cold-item rows 2.2x eval.  Question: do the blend's family mix (rglgb vs the sphere lineage) or A1's exposure gain depend
on the item's click evidence?  If they do, (i) the val-fitted fixed weights are tuned for a cold-item-heavy mix, and
(ii) an item-evidence-dependent g is a leak-free correction that eval would reward in a known direction.
Columns over A1 (fm_d3_common.Gate, 4 user folds, noise control):
  cen(probit rglgb - probit sphere sub-blend) x {1, zc(log1p item clicks), cold flag (< 5 clicks), warm flag (>= 20)};
  cen(ex_cos) x {zc(log1p item clicks), cold flag, warm flag}; A1 residual x zc(log1p item clicks);
  in-sample optimal g of cen(ex_cos) over probit(blend) by item click bin.
Label use: pre-C4 train labels for item click counts (strictly before C4); val labels only through the cross-fit g.  ~1.1 GB, 3 min.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import norm
from fm_d3_common import *                       # noqa
from fm_cohorts import POOL, W0, rk
from r5b_expo import _unit, NU, NI

F32 = np.float32; C4 = T0 + 4 * DAY; K = 24
_z = np.load(f"{ROOT}/data/train.npz")
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off")}
y, ri, blend, s0 = load_a1(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri); uimp, hl, dh = cv["uimp"], cv["hl"], cv["dh"]
pb = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6)); resid = s0 - pb
z = np.load(POOL)
sph = rk(sum(W0[k] * rk(z[f"va_{k}"]) for k in W0 if k != "rglgb")); rg = rk(z["va_rglgb"])
diff = norm.ppf(np.clip(rg, 1e-6, 1 - 1e-6)) - norm.ppf(np.clip(sph, 1e-6, 1 - 1e-6))
r_ts = T["e_ts"][T["r_ev"]]; m = r_ts < C4
base_u, base_i = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64)
clk4 = np.bincount(base_i, weights=T["r_click"][m], minlength=NI)
tgt_u, tgt_i = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64)
ic = clk4[tgt_i]; lic = np.log1p(ic); zc = lambda v: (v - v.mean()) / (v.std() + 1e-12)
cold = (ic < 5).astype(float); warm = (ic >= 20).astype(float)
print(f"val rows: item < 5 pre-C4 clicks {cold.mean():.3f}, >= 20 {warm.mean():.3f}")
su = np.r_[base_u, tgt_u]; si = np.r_[base_i, tgt_i]
key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
_, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0)
o = np.argsort(-s); Fi = _unit(Vt[o].T * np.sqrt(s[o])).astype(F32); del M, Mn
nb = np.bincount(base_u, minlength=NU).astype(F32)
Pb = np.zeros((NU, K), F32); np.add.at(Pb, base_u, Fi[base_i])
fi = Fi[tgt_i]; own = fi.reshape(-1, 10, K).sum(1)
eu = (Pb[tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] + 10)[:, None]
ex_cos = (eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9); zx = cen(ex_cos); say("svd")

grid = np.r_[0:0.101:0.005]
print("in-sample optimal g of cen(ex_cos) over probit(blend) by item click bin (row AUC inside the bin): " + " ".join(
    f"{lo}-{hi}:g={grid[np.argmax([AUC(y[mm], pb[mm] + g * zx[mm]) for g in grid])]:.3f}"
    for lo, hi in ((0, 0), (1, 4), (5, 19), (20, 10 ** 9)) for mm in [(ic >= lo) & (ic <= hi)]))
print("within-event AUC of ex_cos / blend / A1 on events whose clicked item is in the bin (clicked-row item bin):")
yy = y.reshape(-1, 10); icr = ic.reshape(-1, 10); hc = yy.sum(1) == 1
cib = np.where(hc, icr[np.arange(E), yy.argmax(1)], -1)
for lo, hi in ((0, 0), (1, 4), (5, 19), (20, 10 ** 9)):
    me = np.repeat((cib >= lo) & (cib <= hi), 10)
    print(f"  clicked item {lo}-{hi} clicks: events {me.sum() // 10:,} ex_cos {within_auc(ex_cos, y, me):.4f} blend {within_auc(blend, y, me):.4f} A1 {within_auc(s0, y, me):.4f} rglgb {within_auc(rg, y, me):.4f} sphere {within_auc(sph, y, me):.4f}")

G = Gate(y, s0, E); res = {}; rng = np.random.default_rng(1)
res["noise"] = G.one(cen(rng.normal(size=n)), "control: noise", zx)
res["rg - sph"] = G.one(cen(diff), "control: cen(probit rglgb - probit sphere)", zx)
res["rg - sph x log clicks"] = G.one(cen(diff * zc(lic)), "(rg - sph) x zc(log1p item clicks)", zx)
res["rg - sph x cold"] = G.one(cen(diff * cold), "(rg - sph) x cold item (< 5)", zx)
res["rg - sph x warm"] = G.one(cen(diff * warm), "(rg - sph) x warm item (>= 20)", zx)
res["ex_cos x log clicks"] = G.one(cen(zx * zc(lic)), "cen(ex_cos) x zc(log1p item clicks)", zx)
res["ex_cos x cold"] = G.one(cen(zx * cold), "cen(ex_cos) x cold item", zx)
res["ex_cos x warm"] = G.one(cen(zx * warm), "cen(ex_cos) x warm item", zx)
res["A1 resid x log clicks"] = G.one(cen(resid * zc(lic)), "A1 residual x zc(log1p item clicks)", zx)
res["log clicks"] = G.one(cen(lic), "control: log1p item clicks (item prior, in the pool)", zx)
res["sph - rg x log uimp"] = G.one(cen(diff * zc(np.log1p(uimp))), "(rg - sph) x zc(log1p u_imp)", zx)
res["sph - rg x log hlen"] = G.one(cen(diff * zc(np.log1p(hl))), "(rg - sph) x zc(log1p h_len)", zx)
print("\nsummary (held-out delta over A1, 4 user folds):")
for k, v in sorted(res.items(), key=lambda kv: -kv[1][0].mean()):
    print(f"  {v[0].mean():+.6f} ({(v[0] > 0).sum()}/4) {k}")
say("done")
