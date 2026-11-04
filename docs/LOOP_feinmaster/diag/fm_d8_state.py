"""fm-discoverer round 8, F29 prototype: short-term USER STATE at the val event (time-robust by construction if real: it uses
only the user's most recent pre-cutoff events, which eval has in the same form at C7).
Columns (event-level, standardised, constant within the event):
  last_hc   : has-click of the user's last event < C4 minus the user's shrunk mean has-click (A 5)
  ewma3     : exponentially weighted (half-life 3 events) recent has-click minus the shrunk mean
  gap_last  : log minutes between the user's last two events < C4 (session tempo)
  last_hc x tempo : last_hc x std(-log1p(hours from the last pre-C4 event to the val event))  (state should fade with time)
Train diagnostic first (fm_d8 session): has-click vs inter-event gap within user is flat (user-demeaned -0.008..+0.005 over
gap bins with n >= 4k); R143 (box5) found no AR excess over a static c_u; this gate checks whether the residual exists over P5.
Leak-free: events e_ts < C4 (labels) and the val event's own timestamp; val labels only in AUCs / cross-fitted g.
"""
from fm_d8_common import *

C = T["e_ts"] < C4
o = np.argsort(T["r_ev"], kind="stable")
hc = T["r_click"][o].reshape(-1, 10).sum(1).astype(np.float64)
eu = T["e_user"].astype(np.int64); ets = T["e_ts"]
idx = np.flatnonzero(C); idx = idx[np.lexsort((ets[idx], eu[idx]))]
u, t, h = eu[idx], ets[idx], hc[idx]
NU = int(eu.max()) + 1
n_u = np.bincount(u, minlength=NU).astype(float); k_u = np.bincount(u, weights=h, minlength=NU)
pg = h.mean(); A = 5.0
p_u = (k_u + A * pg) / (n_u + A)
last = np.full(NU, -1); last[u] = np.arange(len(u))           # index of the last pre-C4 event per user
# ewma over each user's sequence (half-life 3 events)
lam = 0.5 ** (1 / 3); ew = np.zeros(len(u)); wsum = np.zeros(len(u))
for i in range(len(u)):
    if i > 0 and u[i] == u[i - 1]:
        ew[i] = lam * ew[i - 1] + h[i]; wsum[i] = lam * wsum[i - 1] + 1
    else:
        ew[i] = h[i]; wsum[i] = 1
j = last[vuser]; has = j >= 0
last_hc = np.where(has, h[np.maximum(j, 0)] - p_u[vuser], 0.0)
ewma3 = np.where(has, (ew[np.maximum(j, 0)] + A * p_u[vuser]) / (wsum[np.maximum(j, 0)] + A) - p_u[vuser], 0.0)
prev_ok = has & (j >= 1) & (u[np.maximum(j - 1, 0)] == vuser)
gap_last = np.where(prev_ok, np.log1p((t[np.maximum(j, 0)] - t[np.maximum(j - 1, 0)]) / 60.0), 0.0)
since = np.where(has, (T["e_ts"][vev] - t[np.maximum(j, 0)]) / 3600.0, 200.0)
tempo = std(-np.log1p(since))
say(f"val users with a pre-C4 event {has.mean():.3f}; median hours since last event {np.median(since[has]):.1f}")
yev = y.reshape(-1, 10).sum(1)
cols = {"last_hc": last_hc, "ewma3": ewma3, "gap_last": gap_last, "last_hc x tempo": std(last_hc) * tempo,
        "ewma3 x tempo": std(ewma3) * tempo}
for k, v in cols.items():
    print(f"  {k}: corr with val has-click {np.corrcoef(v, yev)[0, 1]:+.4f}", flush=True)
for k, v in cols.items():
    gate(evcol(std(v)), f"F29 {k} (event-level)")
