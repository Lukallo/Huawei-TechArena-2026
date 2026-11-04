"""fm-discoverer round 8, F30 prototype: EVIDENCE-DEPENDENT SCORE SCALE of P5 (slope, not level, per user evidence).

Mechanism: the AUC-optimal score is the posterior predictive p. A blend's score for a user with little evidence should be
compressed toward the population (its spread is partly estimation noise), a heavy user's expanded. magpie's audit found no
cohort LEVEL error (per-bin offsets null) and Q48 found no per-segment blend weight; neither tested a continuous SLOPE on the
final score itself, split into its between-event (event mean) and within-event parts.
Columns (residuals over P5, standardised): zE = s0 - mean(s0), ev = log1p(pre-C4 events of the user) standardised,
  slope_all   = std(zE * ev)
  slope_between = std(evmean(zE) * ev)          (event mean part)
  slope_within  = std(cen-part(zE) * ev)        (within-event part)
  same with ev = log1p(pre-C4 clicks + warm-up clicks), and with the delay (log1p h from C4) in place of ev.
Leak-free: P5 val scores, counts of the user's events / clicks before C4 and warm-up clicks h_ts < T0, the val event's own
timestamp; val labels only in AUCs / cross-fitted g.
"""
from fm_d8_common import *

C = T["e_ts"] < C4
o = np.argsort(T["r_ev"], kind="stable")
hc = T["r_click"][o].reshape(-1, 10).sum(1).astype(np.float64)
eu = T["e_user"].astype(np.int64); NU = int(eu.max()) + 1
n_u = np.bincount(eu[C], minlength=NU).astype(float); k_u = np.bincount(eu[C], weights=hc[C], minlength=NU)
hu = np.repeat(eu, np.diff(T["h_off"])); m = T["h_ts"] < T0
key = np.unique(np.stack([hu[m], T["h_item"][m].astype(np.int64), T["h_ts"][m]]), axis=1)
nw = np.bincount(key[0], minlength=NU).astype(float)
ev_n = evcol(std(np.log1p(n_u[vuser])))
ev_c = evcol(std(np.log1p(k_u[vuser] + nw[vuser])))
ev_d = std(np.log1p(dh))
z = s0 - s0.mean()
zm = np.repeat(z.reshape(-1, 10).mean(1), 10)
zw = z - zm
say(f"sd event-mean part {zm.std():.3f}, within part {zw.std():.3f}")
for nm, e in (("events", ev_n), ("clicks", ev_c), ("delay", ev_d)):
    gate(std(z * e), f"F30 slope_all x {nm}")
    gate(std(zm * e), f"F30 slope_between x {nm}")
    gate(std(zw * e), f"F30 slope_within x {nm}")
