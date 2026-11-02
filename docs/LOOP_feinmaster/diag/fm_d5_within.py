#!/usr/bin/env python3
"""fm-discoverer round 5, D5b: within-slate columns over A1 that the pool's families may hold only implicitly:
  (1) taste x fatigue / re-show interactions: within-centred probit(blend) (pc) times seen-before, log1p prior impressions,
      in-history flag, and ex_cos; in-history x small history (1/h_len, h <= 4), in-history x recency position from the
      end of the history (re-shows are recency-weighted, RESEARCH_ROUND4 H3);
  (2) per-user popularity lean (RESEARCH_ROUND4 H1: real, stack +0.0000 on the GBDT): eta_u = mean log imps of the user's
      pre-C4 clicked items minus mean log imps of their shown items, shrunk (K = 20); column eta_u x zc(log w_i); plus
      slate-popularity-level x zc(log w_i) (does a popular slate make the popular item the pick?);
  (3) Bradley-Terry item appeal from WITHIN-slate comparisons only (pre-C4 click events, MM iterations, prior pseudo-counts),
      i.e. an item-appeal estimate free of the has-click / user-propensity confound in item CTR; all events, and h <= 4
      events only applied to h <= 4 rows; control: plain pre-C4 item CTR (dead in round 3).
All columns within-centred (cen), gated over A1 with fm_d3_common.Gate (4 user folds), within noise control.
Label use: pre-C4 labels for eta_u, BT appeal and item CTR (strictly before C4); val labels only through the cross-fit g.
~1.6 GB (svds), ~5 min.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import norm
from fm_d3_common import *                       # noqa
from r5b_expo import _unit, first_event_mask, NU, NI

F32 = np.float32; C4 = T0 + 4 * DAY; K = 24
_z = np.load(f"{ROOT}/data/train.npz")
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
y, ri, blend, s0 = load_a1(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri); uimp, hl, dh = cv["uimp"], cv["hl"], cv["dh"]
r_ts = T["e_ts"][T["r_ev"]]; m = r_ts < C4
base_u, base_i, base_y = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64), T["r_click"][m].astype(np.int64)
base_ev = T["r_ev"][m]
tgt_u, tgt_i, tgt_ts = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64), r_ts[ri]
tgt_ev = T["r_ev"][ri]; ev = tgt_ev.reshape(-1, 10)[:, 0]; ho = T["h_off"]
assert first_event_mask(tgt_u, tgt_ts).all()
hn = ho[ev + 1] - ho[ev]
hidx = np.concatenate([np.arange(ho[e], ho[e + 1]) for e in ev])
hu = np.repeat(T["e_user"][ev].astype(np.int64), hn); hit = T["h_item"][hidx].astype(np.int64)
assert (T["h_ts"][hidx] < C4).all()
pos_from_end = np.concatenate([np.arange(k, 0, -1) for k in hn])          # 1 = newest
say(f"base {len(base_u):,} rows ({base_y.sum():,} clicks); targets {n:,}")

# exposure factors (production definition) for ex_cos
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
say("svd")

pc = cen(norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6)))        # within-centred pool probit (unit sd)
zx = cen(ex_cos)
# (1) repeat / re-show structure
pk, pcnt = np.unique(base_u * NI + base_i, return_counts=True); tk = tgt_u * NI + tgt_i
p = np.minimum(np.searchsorted(pk, tk), len(pk) - 1); hitp = pk[p] == tk
nprior = np.where(hitp, pcnt[p], 0).astype(np.float64)
hkey = hu * NI + hit
hk, first = np.unique(hkey, return_index=True)             # for duplicates keep the newest position: compute min pos per key
minpos = np.full(len(hk), 99); np.minimum.at(minpos, np.searchsorted(hk, hkey), pos_from_end)
q = np.minimum(np.searchsorted(hk, tk), len(hk) - 1); inh = (hk[q] == tk)
inh_pos = np.where(inh, minpos[q], 0).astype(np.float64)
hl_f = hl.astype(np.float64)
print(f"rows: seen before {hitp.mean():.4f}, in history {inh.mean():.4f}; in-history rows with h <= 4 {(inh & (hl <= 4)).mean():.5f}")
# (2) user popularity lean
imps_i = np.bincount(base_i, minlength=NI).astype(np.float64); logw = np.log1p(imps_i)
zlw = (logw - logw[base_i].mean()) / logw[base_i].std()
sh_sum = np.bincount(base_u, weights=zlw[base_i], minlength=NU); sh_n = np.bincount(base_u, minlength=NU)
ck_m = base_y == 1
cl_sum = np.bincount(base_u[ck_m], weights=zlw[base_i[ck_m]], minlength=NU); cl_n = np.bincount(base_u[ck_m], minlength=NU)
KS = 20.0
eta = (cl_sum - cl_n * (sh_sum / np.maximum(sh_n, 1))) / (cl_n + KS)      # shrunk clicked-minus-shown popularity
eta_t = eta[tgt_u]
print(f"eta_u: sd over users with >= 1 click {eta[cl_n > 0].std():.4f}; rows with eta != 0 {np.mean(eta_t != 0):.3f}")
slate_lvl = np.repeat(zlw[tgt_i].reshape(-1, 10).mean(1), 10)
# (3) Bradley-Terry appeal from within-slate comparisons (pre-C4 click events only)
def bt_appeal(mask_ev, iters=30, prior=20.0, tag=""):
    """MM for the Luce model: a_i = (w_i + prior*a0) / (sum over slates containing i of 1/sum_j a_j + prior)."""
    rows = mask_ev[base_ev]
    ev_hc = np.bincount(base_ev, weights=base_y, minlength=len(T["e_ts"])) > 0
    rows &= ev_hc[base_ev]
    bi, by = base_i[rows], base_y[rows]
    bev = np.unique(base_ev[rows], return_inverse=True)[1]
    w = np.bincount(bi, weights=by, minlength=NI).astype(np.float64)
    a = np.ones(NI)
    for _ in range(iters):
        S = np.bincount(bev, weights=a[bi]); denom = np.bincount(bi, weights=1.0 / S[bev], minlength=NI)
        a = (w + prior * 1.0) / (denom + prior)
        a /= np.exp(np.log(a).mean())
    print(f"  BT{tag}: {len(bi) // 10:,} click events, {len(bi):,} rows; log a sd {np.log(a).std():.3f}; "
          f"corr(log a, log item CTR) {np.corrcoef(np.log(a), np.log((w + 1) / (np.bincount(bi, minlength=NI) + 20)))[0, 1]:.3f}")
    return np.log(a)
hl_ev_all = (T["h_off"][1:] - T["h_off"][:-1])
print("Bradley-Terry appeal fits:")
bt_all = bt_appeal(np.ones(len(T["e_ts"]), bool), tag=" all")
bt_h4 = bt_appeal(hl_ev_all <= 4, tag=" h<=4")
ctr_i = (np.bincount(base_i, weights=base_y, minlength=NI) + 1) / (imps_i + 20)
# within AUC of appeal columns on h <= 4 click events (descriptive)
m4 = hl <= 4
for nm, v in (("BT all", bt_all[tgt_i]), ("BT h<=4", bt_h4[tgt_i]), ("item CTR", np.log(ctr_i[tgt_i])), ("A1", s0)):
    print(f"  within AUC {nm:9s}: all {within_auc(v, y):.4f}  h<=4 {within_auc(v, y, m4):.4f}  new user {within_auc(v, y, coh['new_user']):.4f}  empty {within_auc(v, y, coh['empty']):.4f}")

print(f"\nA1 AUC {AUC(y, s0):.5f} within {within_auc(s0, y):.5f}; blend {AUC(y, blend):.5f}")
G = Gate(y, s0, E); res = {}; rng = np.random.default_rng(1)
res["noise"] = G.one(cen(rng.normal(size=n)), "control: noise, within", zx)
res["control pc"] = G.one(pc, "control: within-centred probit(blend)", zx)
print("\n(1) taste x fatigue / re-show interactions")
cols = {
    "seen-before x pc": hitp * pc,
    "log1p prior imps x pc": np.log1p(nprior) * pc,
    "in-history x pc": inh * pc,
    "ex_cos(c) x pc": zx * pc,
    "in-history flag (control, round 3)": inh.astype(float),
    "in-history x 1/h_len": inh / np.maximum(hl_f, 1),
    "in-history x (h <= 4)": (inh & m4).astype(float),
    "in-history x log position from end": inh * np.log1p(inh_pos),
    "in-history x (newest position)": (inh & (inh_pos == 1)).astype(float),
    "seen-before, not in history": (hitp & ~inh).astype(float),
}
for k, v in cols.items():
    res[k] = G.one(cen(v), k, zx)
print("\n(2) per-user popularity lean (H1) and slate-level popularity x item popularity")
cols2 = {
    "eta_u x zc(log w_i)": eta_t * zlw[tgt_i],
    "zc(log w_i) (control)": zlw[tgt_i],
    "slate pop level x zc(log w_i)": slate_lvl * zlw[tgt_i],
    "eta_u x zc(log w_i) [u_imp > 0]": np.where(uimp > 0, eta_t * zlw[tgt_i], 0.0),
}
for k, v in cols2.items():
    res[k] = G.one(cen(v), k, zx)
print("\n(3) Bradley-Terry within-slate item appeal")
cols3 = {
    "BT appeal (all events)": bt_all[tgt_i],
    "BT appeal minus log item CTR": bt_all[tgt_i] - np.log(ctr_i[tgt_i]),
    "BT appeal (h<=4 events) on h<=4 rows": np.where(m4, bt_h4[tgt_i], 0.0),
    "BT appeal (all) on h<=4 rows": np.where(m4, bt_all[tgt_i], 0.0),
    "BT appeal (all) on new-user rows": np.where(coh["new_user"], bt_all[tgt_i], 0.0),
    "BT (h<=4) minus BT (all), h<=4 rows": np.where(m4, bt_h4[tgt_i] - bt_all[tgt_i], 0.0),
    "log item CTR (control, round 3)": np.log(ctr_i[tgt_i]),
}
for k, v in cols3.items():
    res[k] = G.one(cen(v), k, zx)

print("\nsummary (held-out delta over A1, 4 user folds), best 8:")
for k in sorted((k for k in res if "noise" not in k and "control" not in k), key=lambda k: -res[k][0].mean())[:8]:
    d = res[k][0]; print(f"  {d.mean():+.6f} ({(d > 0).sum()}/4) {k}")
say("done")
