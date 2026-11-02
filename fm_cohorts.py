"""loop-feinmaster shared helpers: r6_rg pool blend, VAL_DAY=4 cohorts, cohort breakdown table.

Cohorts (same definitions as r5l_aa_valcoh.py / docs/R5_LOOP/RESULTS.md Q0 table):
  new user  u_imp = 0 (no train impression of the user before the cutoff)
  empty     h_len = 0 (event carries no click history)
  h 1-4     1 <= h_len <= 4
  delay48   event time - cutoff >= 48 h
Label-free (impressions before the cutoff, the event's own history length and time).
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC

import os
POOL = os.environ.get("POOL") or os.path.join(os.environ.get("FM_POOL_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fm_pool"), "pool_r6_rg.npz")
T0, DAY = 1737331200, 86400
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
rk = lambda v: rankdata(v) / len(v)


def load_pool():
    z = np.load(POOL)
    y = z["y_va"].astype(np.int8); ri = z["va_rowidx"]
    blend = rk(sum(W0[k] * rk(z[f"va_{k}"]) for k in W0))
    rg = rk(z["va_rglgb"])
    return y, ri, blend, rg


def cohort_vars(e_user, e_ts, h_off, ev_of_row, cut, imp_user, imp_ts):
    """per-row u_imp, h_len, delay hours. ev_of_row = event index (into e_*) of each target row;
    imp_user/imp_ts = user and time of every candidate base impression (only those < cut are counted)."""
    NU = int(max(e_user.max(), imp_user.max())) + 1
    m = imp_ts < cut
    nimp = np.bincount(imp_user[m], minlength=NU)
    u = e_user[ev_of_row]
    hl = (h_off[1:] - h_off[:-1])[ev_of_row]
    dh = (e_ts[ev_of_row] - cut) / 3600.0
    return nimp[u], hl, dh


def val_cohorts(T, ri, cut=T0 + 4 * DAY):
    ev = T["r_ev"][ri]
    uimp, hl, dh = cohort_vars(T["e_user"], T["e_ts"], T["h_off"], ev, cut, T["r_user"], T["e_ts"][T["r_ev"]])
    return {"all": np.ones(len(ri), bool), "new_user": uimp == 0, "empty": hl == 0,
            "h1_4": (hl >= 1) & (hl <= 4), "delay48": dh >= 48}, dict(uimp=uimp, hl=hl, dh=dh)


def within_auc(s, y, mask=None):
    S = s.reshape(-1, 10); Y = y.reshape(-1, 10); hc = Y.sum(1) == 1
    if mask is not None:
        hc &= mask.reshape(-1, 10)[:, 0]
    S, Y = S[hc], Y[hc]
    if len(S) == 0:
        return float("nan")
    sp = S[Y == 1]
    return float(((S < sp[:, None]).sum(1) + 0.5 * ((S == sp[:, None]).sum(1) - 1)).mean() / 9)


def cohort_table(y, scores, coh):
    """scores: dict name -> row scores. Returns printable lines: cohort AUC (rows in cohort) and within-event AUC."""
    names = list(scores)
    out = [f"{'cohort':10s} {'events':>6s} " + " ".join(f"{n + ' AUC':>16s} {n + ' within':>16s}" for n in names)]
    for c, m in coh.items():
        cells = []
        for n in names:
            s = scores[n]
            cells.append(f"{AUC(y[m], s[m]):16.5f} {within_auc(s, y, m):16.5f}")
        out.append(f"{c:10s} {m.sum() // 10:6d} " + " ".join(cells))
    return out
