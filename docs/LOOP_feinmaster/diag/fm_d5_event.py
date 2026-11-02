#!/usr/bin/env python3
"""fm-discoverer round 5, D5a: EVENT-LEVEL (between-event, uncentred) exposure / slate geometry as has-click terms over A1.
Rounds 3-4 tested exposure and slate columns only within-centred (cen() removes the event mean by construction), and F7
tested only activity columns at event level. Here each column is an event statistic broadcast to its 10 rows, unit sd
over events (evz), gated over A1 (data/fm_exporesid_va.npy) with fm_d3_common.Gate (4 user folds); event-level noise control.
Columns: mean / max / sd of ex_cos over the slate, |e_u| (profile concentration), slate popularity level (mean item factor 0,
mean log base impressions), slate popularity minus the user's own base popularity level (H1 lean mismatch), slate
exposure coherence (mean pairwise cos of f_i), fraction of the slate seen before by the user, number of history items in
the slate, and the same on h <= 4 events only (z = 0 elsewhere). Label use: none for features; val labels via the cross-fit g.
~1.6 GB (svds 54,456 x 50,000), ~4 min.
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
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
y, ri, blend, s0 = load_a1(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri); uimp, hl, dh = cv["uimp"], cv["hl"], cv["dh"]
r_ts = T["e_ts"][T["r_ev"]]; m = r_ts < C4
base_u, base_i = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64)
tgt_u, tgt_i, tgt_ts = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64), r_ts[ri]
tgt_ev = T["r_ev"][ri]; ev = tgt_ev.reshape(-1, 10)[:, 0]; ho = T["h_off"]
assert first_event_mask(tgt_u, tgt_ts).all()
hidx = np.concatenate([np.arange(ho[e], ho[e + 1]) for e in ev])
hu = np.repeat(T["e_user"][ev].astype(np.int64), ho[ev + 1] - ho[ev]); hit = T["h_item"][hidx].astype(np.int64)
assert (T["h_ts"][hidx] < C4).all()
say(f"base {len(base_u):,} rows; targets {n:,}; history entries {len(hidx):,}")

# production exposure factors (base + target slates), profile = base + own slate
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
ex_cos = (eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)
XC = ex_cos.reshape(-1, 10)
imps_i = np.bincount(base_i, minlength=NI).astype(np.float64); logw = np.log1p(imps_i)
# user's own base popularity level (mean log imps of items shown to the user pre-C4); 0-count users -> slate level
u_sum = np.bincount(base_u, weights=logw[base_i], minlength=NU); u_lvl = u_sum / np.maximum(nb, 1)
slate_lvl = logw[tgt_i].reshape(-1, 10).mean(1)
eu_t = tgt_u.reshape(-1, 10)[:, 0]; has_base = nb[eu_t] > 0
# seen-before flags and history-in-slate counts
pk = np.unique(base_u * NI + base_i); tk = tgt_u * NI + tgt_i
seen = np.isin(tk, pk).reshape(-1, 10)
hk = np.unique(hu * NI + hit); inh = np.isin(tk, hk).reshape(-1, 10)
# slate exposure coherence: mean pairwise cos of unit f_i[1:] inside the slate
fu = _unit(fi[:, 1:]).reshape(-1, 10, K - 1); ssum = fu.sum(1)
coh_s = ((ssum ** 2).sum(1) - 10) / 90.0

evz = lambda v: np.repeat((v - v.mean()) / (v.std() + 1e-12), 10)
hc = y.reshape(-1, 10).sum(1) > 0
print(f"A1 AUC {AUC(y, s0):.5f} within {within_auc(s0, y):.5f}; blend {AUC(y, blend):.5f}; has-click rate {hc.mean():.4f}")
cols = {
    "slate mean ex_cos": XC.mean(1),
    "slate max ex_cos": XC.max(1),
    "slate sd ex_cos": XC.std(1),
    "|e_u[1:]| profile concentration": np.linalg.norm(eu[:, 1:], axis=1).reshape(-1, 10)[:, 0],
    "slate mean item factor 0": fi[:, 0].reshape(-1, 10).mean(1),
    "slate mean log base impressions": slate_lvl,
    "slate pop minus user pop level (lean mismatch)": np.where(has_base, slate_lvl - u_lvl[eu_t], 0.0),
    "|slate pop minus user pop level|": np.where(has_base, np.abs(slate_lvl - u_lvl[eu_t]), 0.0),
    "slate exposure coherence": coh_s,
    "fraction of slate seen before": seen.mean(1),
    "history items in slate (count)": inh.sum(1),
    "control: log1p u_imp": np.log1p(nb[eu_t]),
    "control: h_len": hl.reshape(-1, 10)[:, 0].astype(float),
}
print("event has-click AUC of each column alone (val labels, descriptive):")
for k, v in cols.items():
    a = AUC(hc, v); print(f"  {k:48s} {max(a, 1 - a):.4f} ({'+' if a >= 0.5 else '-'})")

G = Gate(y, s0, E); res = {}; rng = np.random.default_rng(1)
print("\nresidual over A1, event-level columns (unit sd over events), 4 user folds:")
res["noise (event)"] = G.one(evz(rng.normal(size=E)), "control: noise, event-level")
for k, v in cols.items():
    res[k] = G.one(evz(v), k)
print("\nsame, h <= 4 events only (z = 0 elsewhere):")
m4 = hl.reshape(-1, 10)[:, 0] <= 4
for k, v in cols.items():
    if k.startswith("control"):
        continue
    z = np.where(m4, (v - v[m4].mean()) / (v[m4].std() + 1e-12), 0.0)
    res[k + " [h<=4]"] = G.one(np.repeat(z, 10), k + " [h <= 4]")
print("\nsame, delay >= 48 h events only:")
m48 = dh.reshape(-1, 10)[:, 0] >= 48
for k in ("slate mean ex_cos", "slate max ex_cos", "slate sd ex_cos", "slate pop minus user pop level (lean mismatch)", "fraction of slate seen before"):
    v = cols[k]; z = np.where(m48, (v - v[m48].mean()) / (v[m48].std() + 1e-12), 0.0)
    res[k + " [d48]"] = G.one(np.repeat(z, 10), k + " [delay >= 48 h]")
print("\nmulti-column L2 logistic over A1 (all event columns):")
Z = np.column_stack([evz(v) for k, v in cols.items() if not k.startswith("control")])
res["multi"] = G.multi(Z, "all event columns, L2 logistic (lam 100)")
Zn = np.column_stack([evz(rng.normal(size=E)) for _ in range(Z.shape[1])])
res["multi noise"] = G.multi(Zn, "control: same number of noise columns")

print("\nsummary (held-out delta over A1, 4 user folds), best 8:")
for k in sorted((k for k in res if "noise" not in k and not k.startswith("control")), key=lambda k: -res[k][0].mean())[:8]:
    d = res[k][0]; print(f"  {d.mean():+.6f} ({(d > 0).sum()}/4) {k}")
say("done")
