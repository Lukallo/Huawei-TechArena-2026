#!/usr/bin/env python3
"""R103 (box5): simple rates as probit-offset candidates, with method-of-moments beta priors from train events < cut.
MODE=val: cut C4 = T0 + 4 d, rows = pool val rows (adx/pool_rg pool_r6_rg.npz va_rowidx order). MODE=final: cut C7, rows = eval rows in pool
ev_rowid order (pool_r6_rg.npz ev_rowid; the order box2's combo ev sides use).
Columns (all from train events with e_ts < cut; train rows carry labels, history entries are not used for rates):
  item_ctr      row: item clicks / impressions, MoM beta prior over items
  rep_rate      row: the user's click rate on REPEAT impressions (candidate already in that event's history), MoM prior over users,
                times the row's repeat flag (0 when the candidate is not in the scored event's history)
  rep_flag      row: the repeat flag itself (diagnostic)
  utb_hc        event: the user's has-click rate in the scored event's time bucket (e_tb), shrunk to the user's own has-click rate
  u_hc_all      event: the user's has-click rate over all events < cut (MoM prior over users)
  u_hc_24h      event: the same over events in the last 24 h before cut (prior = the user's long-run rate, strength from MoM)
-> OUT/r103_<col>_{va|ev}.npy (float32, row order above)
  MODE=val OUT=box/work/box5_r103 python box/box5_r103_rates.py
"""
import os

import numpy as np

MODE, OUT = os.environ.get("MODE", "val"), os.environ.get("OUT", "box/work/box5_r103"); os.makedirs(OUT, exist_ok=True)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000
cut = T0 + (4 if MODE == "val" else 7) * DAY
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); P = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"].astype(np.float64)
ets = T["e_ts"]; ev_ts = ets[r_ev]


def mom(c, n, w=None):
    """method-of-moments Beta(a, b) for rates c / n over units with n > 0 (weighted by n)."""
    m = n > 0; r = c[m] / n[m]; w = n[m] if w is None else w[m]
    mu = np.average(r, weights=w); var = np.average((r - mu) ** 2, weights=w)
    nbar = np.average(n[m], weights=w); var_b = max(var - mu * (1 - mu) / nbar, 1e-8)
    s = max(mu * (1 - mu) / var_b - 1, 1.0); return mu * s, (1 - mu) * s


def hist_pairs(S, evs):
    """set of (event * NI + item) for the history entries of the given events."""
    off = S["h_off"]; n = off[evs + 1] - off[evs]; idx = np.repeat(off[evs], n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    return np.unique(np.repeat(evs.astype(np.int64), n) * NI + S["h_item"][idx].astype(np.int64))


# training rows before cut
m = ev_ts < cut; tu, ti, tc, te = r_user[m], r_item[m], r_click[m], r_ev[m]
# (a) item CTR
ic, ii = np.bincount(ti, weights=tc, minlength=NI), np.bincount(ti, minlength=NI).astype(np.float64)
a, b = mom(ic, ii); item_ctr = (ic + a) / (ii + a + b)
# (b) repeat-click rate per user
hp = hist_pairs(T, np.unique(te)); rep_tr = np.isin(te.astype(np.int64) * NI + ti, hp)
rc, rn = np.bincount(tu[rep_tr], weights=tc[rep_tr], minlength=NU), np.bincount(tu[rep_tr], minlength=NU).astype(np.float64)
a2, b2 = mom(rc, rn); rep_rate_u = (rc + a2) / (rn + a2 + b2)
# event-level has-click per user
evs = np.unique(te); ehc = np.bincount(te, weights=tc, minlength=len(ets))[evs] > 0
eu = T["e_user"][evs].astype(np.int64); etb = T["e_tb"][evs].astype(np.int64); ets_e = ets[evs]
hc, hn = np.bincount(eu, weights=ehc, minlength=NU), np.bincount(eu, minlength=NU).astype(np.float64)
a3, b3 = mom(hc, hn); u_hc_all = (hc + a3) / (hn + a3 + b3)
NTB = int(max(T["e_tb"].max(), E["e_tb"].max())) + 1
k = eu * NTB + etb; tc_, tn_ = np.bincount(k, weights=ehc, minlength=NU * NTB), np.bincount(k, minlength=NU * NTB).astype(np.float64)
s_tb = sum(mom(tc_, tn_))                                             # prior strength for the user x bucket rate
utb = ((tc_.reshape(NU, NTB) + s_tb * u_hc_all[:, None]) / (tn_.reshape(NU, NTB) + s_tb))
r24 = ets_e >= cut - DAY; h24, n24 = np.bincount(eu[r24], weights=ehc[r24], minlength=NU), np.bincount(eu[r24], minlength=NU).astype(np.float64)
s24 = sum(mom(h24, n24)); u_hc_24h = (h24 + s24 * u_hc_all) / (n24 + s24)
print(f"{MODE} cut {cut}: {m.sum():,} train rows < cut; priors item a+b {a + b:.1f}, repeat {a2 + b2:.1f}, has-click {a3 + b3:.1f}, "
      f"user x tb {s_tb:.1f}, 24h {s24:.1f}; repeat share of train rows {rep_tr.mean():.3f}", flush=True)
# scored rows
if MODE == "val":
    R = P["va_rowidx"].astype(np.int64); S = T; ev_r = r_ev[R]; u_r, i_r = r_user[R], r_item[R]
else:
    rid = E["r_rowid"].astype(str); o = {x: j for j, x in enumerate(rid)}; R = np.array([o[x] for x in P["ev_rowid"].astype(str)], np.int64)
    S = E; ev_r = E["r_ev"][R]; u_r, i_r = E["r_user"][R].astype(np.int64), E["r_item"][R].astype(np.int64)
assert (S["e_ts"][ev_r] >= cut).all(), "scored rows must lie after the cut"
assert len(R) % 10 == 0 and (ev_r.reshape(-1, 10) == ev_r.reshape(-1, 10)[:, :1]).all(), "rows are not in 10-row event runs"
rep_flag = np.isin(ev_r.astype(np.int64) * NI + i_r, hist_pairs(S, np.unique(ev_r))).astype(np.float64)
cols = {"item_ctr": item_ctr[i_r], "rep_rate": rep_rate_u[u_r] * rep_flag, "rep_flag": rep_flag,
        "utb_hc": utb[u_r, S["e_tb"][ev_r].astype(np.int64)], "u_hc_all": u_hc_all[u_r], "u_hc_24h": u_hc_24h[u_r]}
tag = "va" if MODE == "val" else "ev"
for n, v in cols.items():
    assert np.isfinite(v).all(), n; np.save(f"{OUT}/r103_{n}_{tag}.npy", v.astype(np.float32))
print(f"R103_OK {MODE}: {len(R):,} rows; repeat-flag share {rep_flag.mean():.3f}; " + ", ".join(f"{n} mean {v.mean():.4f}" for n, v in cols.items()), flush=True)
if MODE == "val":
    from sklearn.metrics import roc_auc_score
    y = P["y_va"].astype(int); print("  single-column AUC: " + ", ".join(f"{n} {roc_auc_score(y, v):.4f}" for n, v in cols.items()))
