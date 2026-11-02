#!/usr/bin/env python3
"""fm-discoverer round 4, D4b: does the eval delay shift (to 168 h; 16.8% of eval events >= 48 h vs 8.3% on val) change what
A1 / the blend should do?  Val side (labels, 4 user folds over A1 as in fm_d3_common): the exposure term's value by delay
bin, delay-dependent gains as interaction columns.  Eval side (no labels): the pool's and A1's event-level and within-event
statistics by delay bin to 168 h, read against the same statistics on val (0-72 h), i.e. does anything break beyond 72 h?
  (1) within-event AUC of ex_cos_old (A1's main term) by delay bin x h_len bin; A1-minus-blend within AUC by delay bin;
      in-sample optimal g of cen(ex_cos) over probit(blend) by delay bin;
  (2) residuals over A1: cen(ex_cos) x zc(log delay), x (delay >= 48 h), A1's own residual term x zc(log delay),
      A1 residual x zc(log1p u_imp) (does the exposure gain depend on how much base evidence the profile has?);
  (3) eval vs val by delay bin: event mean / max / within sd of probit(blend), within-event Spearman rglgb vs the sphere
      sub-blend, A1 residual sd, share of new users and h_len mix (what the val gate never sees: eval bins 72-168 h).
Label-free features; val labels only through the cross-fit g.  ~1.7 GB, ~5 min.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import norm, rankdata, spearmanr
from fm_d3_common import *                       # noqa
from fm_cohorts import POOL, W0, rk
from r5b_expo import _unit, first_event_mask, NU, NI

F32 = np.float32; C4 = T0 + 4 * DAY; C7 = T0 + 7 * DAY; K = 24
_z = np.load(f"{ROOT}/data/train.npz")
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "h_off")}
y, ri, blend, s0 = load_a1(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri); uimp, hl, dh = cv["uimp"], cv["hl"], cv["dh"]
pb = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6))        # the probit blend (A1's offset); A1 residual = s0 - pb
resid = s0 - pb
r_ts = T["e_ts"][T["r_ev"]]; m = r_ts < C4
base_u, base_i = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64)
tgt_u, tgt_i, tgt_ts = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64), r_ts[ri]
assert first_event_mask(tgt_u, tgt_ts).all()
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
ex_cos = (eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)
zx = cen(ex_cos); say("svd + ex_cos")
print(f"A1 AUC {AUC(y, s0):.5f} within {within_auc(s0, y):.5f}; blend {AUC(y, blend):.5f} within {within_auc(blend, y):.5f}; "
      f"A1 residual sd {resid.std():.4f}, corr(resid, 0.03 zx) {np.corrcoef(resid, zx)[0, 1]:.3f}")

DB = [(0, 12), (12, 24), (24, 48), (48, 72)]; HB = [(0, 0), (1, 4), (5, 19), (20, 20)]
dhe, hle, uie = dh.reshape(-1, 10)[:, 0], hl.reshape(-1, 10)[:, 0], uimp.reshape(-1, 10)[:, 0]
print("\n(1) within-event AUC of ex_cos_old by delay bin x h_len bin (val); A1 - blend within AUC by delay bin")
for a, b in HB:
    me = (hle >= a) & (hle <= b)
    print(f"  h{a}-{b}: " + " ".join(f"{lo}-{hi}h:{within_auc(ex_cos, y, np.repeat(me & (dhe >= lo) & (dhe < hi), 10)):.4f}" for lo, hi in DB)
          + f"  (events {me.sum():,})")
print("  all  : " + " ".join(f"{lo}-{hi}h:{within_auc(ex_cos, y, np.repeat((dhe >= lo) & (dhe < hi), 10)):.4f}" for lo, hi in DB))
print("  new users: " + " ".join(f"{lo}-{hi}h:{within_auc(ex_cos, y, np.repeat((uie == 0) & (dhe >= lo) & (dhe < hi), 10)):.4f}" for lo, hi in DB))
print("  A1 - blend within AUC: " + " ".join(
    f"{lo}-{hi}h:{within_auc(s0, y, np.repeat((dhe >= lo) & (dhe < hi), 10)) - within_auc(blend, y, np.repeat((dhe >= lo) & (dhe < hi), 10)):+.5f}" for lo, hi in DB))
print("  A1 - blend row AUC inside the bin: " + " ".join(
    f"{lo}-{hi}h:{AUC(y[np.repeat((dhe >= lo) & (dhe < hi), 10)], s0[np.repeat((dhe >= lo) & (dhe < hi), 10)]) - AUC(y[np.repeat((dhe >= lo) & (dhe < hi), 10)], blend[np.repeat((dhe >= lo) & (dhe < hi), 10)]):+.5f}" for lo, hi in DB))
grid = np.r_[0:0.101:0.005]
print("  in-sample optimal g of cen(ex_cos) over probit(blend), by delay bin (row AUC inside the bin): " + " ".join(
    f"{lo}-{hi}h:g={grid[np.argmax([AUC(y[mm], pb[mm] + g * zx[mm]) for g in grid])]:.3f}"
    for lo, hi in DB for mm in [np.repeat((dhe >= lo) & (dhe < hi), 10)]))
print("  same by h_len bin: " + " ".join(
    f"h{a}-{b}:g={grid[np.argmax([AUC(y[mm], pb[mm] + g * zx[mm]) for g in grid])]:.3f}"
    for a, b in HB for mm in [np.repeat((hle >= a) & (hle <= b), 10)]))
print("  same by u_imp bin: " + " ".join(
    f"u{a}-{b}:g={grid[np.argmax([AUC(y[mm], pb[mm] + g * zx[mm]) for g in grid])]:.3f}"
    for a, b in ((0, 0), (1, 20), (21, 60), (61, 10 ** 6)) for mm in [np.repeat((uie >= a) & (uie <= b), 10)]))

print("\n(2) delay-dependent gains over A1 (4 user folds)")
G = Gate(y, s0, E); res = {}; rng = np.random.default_rng(1)
res["noise"] = G.one(cen(rng.normal(size=n)), "control: noise", zx)
zc = lambda v: (v - v.mean()) / (v.std() + 1e-12)
ld = zc(np.log1p(dh)); d48 = zc((dh >= 48).astype(float)); lu = zc(np.log1p(uimp)); lh = zc(np.log1p(hl))
res["ex_cos x log delay"] = G.one(cen(zx * ld), "cen(ex_cos) x zc(log delay)", zx)
res["ex_cos x delay>=48"] = G.one(cen(zx * d48), "cen(ex_cos) x zc(delay >= 48 h)", zx)
res["A1 resid x log delay"] = G.one(cen(resid * ld), "A1 residual x zc(log delay)", zx)
res["A1 resid x log uimp"] = G.one(cen(resid * lu), "A1 residual x zc(log1p u_imp)", zx)
res["A1 resid x log hlen"] = G.one(cen(resid * lh), "A1 residual x zc(log1p h_len)", zx)
res["A1 resid x log delay x log uimp"] = G.one(cen(resid * ld * lu), "A1 residual x zc(log delay) x zc(log1p u_imp)", zx)
res["control: A1 resid"] = G.one(cen(resid), "control: A1 residual itself (already in A1)", zx)

print("\n(3) eval vs val by delay bin (pool scores, no labels)")
z = np.load(POOL)
Ez = np.load(f"{ROOT}/data/eval.npz", allow_pickle=True)
# pool ev_* arrays are in ev_rowid order, NOT eval.npz row order: map them through the rowid strings
pos = {rid: i for i, rid in enumerate(Ez["r_rowid"])}
perm = np.fromiter((pos[rid] for rid in z["ev_rowid"]), np.int64, len(z["ev_rowid"]))
def to_eval_order(a):
    out = np.empty_like(a); out[perm] = a; return out
e_ts_ev = Ez["e_ts"][Ez["r_ev"]]; dh_ev = (e_ts_ev - C7) / 3600.0
ho = Ez["h_off"]; hl_ev = (ho[1:] - ho[:-1])[Ez["r_ev"]]
nimp_tr = np.bincount(T["r_user"], minlength=NU); ui_ev = nimp_tr[Ez["r_user"]]
a1_ev = np.load(f"{ROOT}/data/fm_exporesid_ev.npy"); pb_ev = np.load(f"{ROOT}/data/fm_exporesid_evblend.npy")
resid_ev = a1_ev - pb_ev
def stats(pbv, rgv, sphv, resv, hlv, uiv, mask):
    P = pbv[mask].reshape(-1, 10); ne = len(P)
    rg = rgv[mask].reshape(-1, 10); sh = sphv[mask].reshape(-1, 10)
    rho = np.nanmean([spearmanr(rg[i], sh[i])[0] for i in range(0, ne, max(1, ne // 3000))])
    return (f"n={ne:6d} mean {P.mean():+.3f} max {P.max(1).mean():+.3f} wsd {P.std(1).mean():.3f} rho(rg,sph) {rho:.3f} "
            f"resid wsd {resv[mask].reshape(-1, 10).std(1).mean():.4f} new {np.mean(uiv[mask].reshape(-1, 10)[:, 0] == 0):.3f} "
            f"h0 {np.mean(hlv[mask].reshape(-1, 10)[:, 0] == 0):.3f} h1-4 {np.mean((hlv[mask].reshape(-1, 10)[:, 0] >= 1) & (hlv[mask].reshape(-1, 10)[:, 0] <= 4)):.3f}")
sph_va = rk(sum(W0[k] * rk(z[f"va_{k}"]) for k in W0 if k != "rglgb")); rg_va = rk(z["va_rglgb"])
blend_ev = to_eval_order(rk(sum(W0[k] * rk(z[f"ev_{k}"]) for k in W0))); pbe = norm.ppf(np.clip(blend_ev, 1e-6, 1 - 1e-6))
sph_ev = to_eval_order(rk(sum(W0[k] * rk(z[f"ev_{k}"]) for k in W0 if k != "rglgb"))); rg_ev = to_eval_order(rk(z["ev_rglgb"]))
print(f"  eval blend term check: corr(pbe, evblend file) {np.corrcoef(pbe, pb_ev)[0, 1]:.6f}")
DBE = [(0, 12), (12, 24), (24, 48), (48, 72), (72, 96), (96, 120), (120, 144), (144, 169)]
for lo, hi in DB:
    print(f"  val  {lo:3d}-{hi:3d}h " + stats(pb, rg_va, sph_va, resid, hl, uimp, (dh >= lo) & (dh < hi)))
for lo, hi in DBE:
    mk = (dh_ev >= lo) & (dh_ev < hi)
    if mk.sum():
        print(f"  eval {lo:3d}-{hi:3d}h " + stats(pbe, rg_ev, sph_ev, resid_ev, hl_ev, ui_ev, mk))
# at fixed h_len: event mean of the probit blend, val vs eval (the has-click channel's extrapolation)
print("  event mean probit(blend) by h_len bin, val 0-72 h | eval 0-168 h:")
for a, b in HB:
    mv = (hl >= a) & (hl <= b); mev = (hl_ev >= a) & (hl_ev <= b)
    print(f"    h{a}-{b}: val " + " ".join(f"{lo}-{hi}:{pb[mv & (dh >= lo) & (dh < hi)].mean():+.3f}" for lo, hi in DB)
          + " | eval " + " ".join(f"{lo}-{hi}:{pbe[mev & (dh_ev >= lo) & (dh_ev < hi)].mean():+.3f}" for lo, hi in DBE if (mev & (dh_ev >= lo) & (dh_ev < hi)).sum() > 50))
print("  A1 residual sd (within) by h_len bin, val | eval:")
for a, b in HB:
    mv = (hl >= a) & (hl <= b); mev = (hl_ev >= a) & (hl_ev <= b)
    print(f"    h{a}-{b}: val " + " ".join(f"{lo}-{hi}:{resid[mv & (dh >= lo) & (dh < hi)].reshape(-1, 10).std(1).mean():.4f}" for lo, hi in DB)
          + " | eval " + " ".join(f"{lo}-{hi}:{resid_ev[mev & (dh_ev >= lo) & (dh_ev < hi)].reshape(-1, 10).std(1).mean():.4f}" for lo, hi in DBE if (mev & (dh_ev >= lo) & (dh_ev < hi)).sum() > 50))

print("\nsummary (held-out delta over A1, 4 user folds):")
for k, v in sorted(res.items(), key=lambda kv: -kv[1][0].mean()):
    print(f"  {v[0].mean():+.6f} ({(v[0] > 0).sum()}/4) {k}")
say("done")
