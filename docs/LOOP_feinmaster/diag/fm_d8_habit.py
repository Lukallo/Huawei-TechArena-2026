"""fm-discoverer round 8, F27 prototype: user x time-of-day / weekend HABIT as an event-level column over P5.

Mechanism tested: global time of day is flat (has-click 0.627-0.632 by 6-h block), but a user's click propensity may depend on
whether the session falls in the user's usual block (habit) or on a weekend vs weekday for that user.
Columns (event-level, constant within the 10 val rows of an event; uncentred, standardised):
  hc_tb  : shrunk logit has-click of the user's pre-C4 events in the val event's 6-h block minus the user's overall shrunk logit
  act_tb : log share of the user's pre-C4 events (+ warm-up history clicks) that fall in the val event's block / global share
  hc_dt  : same as hc_tb for weekend/weekday (e_dt)
  hist_tb: log share of the user's warm-up history clicks (h_ts < T0) in the block / global share
  delay  : log1p(delay h from C4) (control for the time-robustness question; Q43 said dead)
Leak-free: only events e_ts < C4 (their labels and slates) and history clicks h_ts < T0; the val event contributes only its own
timestamp (block, weekend flag, delay). Val labels enter AUCs and the cross-fitted g only.
"""
from fm_d8_common import *

C = T["e_ts"] < C4
o = np.argsort(T["r_ev"], kind="stable")
hc = T["r_click"][o].reshape(-1, 10).sum(1).astype(np.float64)
NU = int(T["e_user"].max()) + 1
eu, tb, dt = T["e_user"].astype(np.int64), T["e_tb"].astype(np.int64), T["e_dt"].astype(np.int64)
n_u = np.bincount(eu[C], minlength=NU).astype(float); k_u = np.bincount(eu[C], weights=hc[C], minlength=NU)
pg = hc[C].mean()
A = 5.0
p_u = (k_u + A * pg) / (n_u + A)
lg = lambda p: np.log(p / (1 - p))
vtb, vdt = tb[vev], dt[vev]


def hab(key, nk, vkey):
    idx = eu * nk + key
    n = np.bincount(idx[C], minlength=NU * nk).astype(float); k = np.bincount(idx[C], weights=hc[C], minlength=NU * nk)
    j = vuser * nk + vkey
    pb = (k[j] + A * p_u[vuser]) / (n[j] + A)
    sh = (n[j] + 1) / (n_u[vuser] + nk)
    gsh = np.bincount(key[C], minlength=nk)[vkey] / C.sum()
    return lg(pb) - lg(p_u[vuser]), np.log(sh / gsh), n[j]


hc_tb, act_tb, n_tb = hab(tb, 4, vtb)
hc_dt, act_dt, n_dt = hab(dt, 2, vdt)
hu = np.repeat(eu, np.diff(T["h_off"])); m = T["h_ts"] < T0
# warm-up history is replicated across a user's events: dedupe by (user, item, ts)
key = np.unique(np.stack([hu[m], T["h_item"][m].astype(np.int64), T["h_ts"][m]]), axis=1)
htb = ((key[2] - T0) % DAY) // (6 * 3600)
nh = np.bincount(key[0] * 4 + htb, minlength=NU * 4).astype(float); nhu = np.bincount(key[0], minlength=NU).astype(float)
gh = np.bincount(htb, minlength=4) / len(htb)
hist_tb = np.log((nh[vuser * 4 + vtb] + 1) / (nhu[vuser] + 4) / gh[vtb])
say(f"val events {E}; mean n in block {n_tb.mean():.2f}; sd hc_tb {hc_tb.std():.3f} act_tb {act_tb.std():.3f} hc_dt {hc_dt.std():.3f}"
    f" hist_tb {hist_tb.std():.3f}; warm-up clicks dedup {key.shape[1]}")
yev = y.reshape(-1, 10).sum(1)
for nm, v in (("hc_tb", hc_tb), ("act_tb", act_tb), ("hc_dt", hc_dt), ("act_dt", act_dt), ("hist_tb", hist_tb)):
    print(f"  {nm}: corr with val has-click {np.corrcoef(v, yev)[0, 1]:+.4f}")
noise() if len(sys.argv) < 2 else None
for nm, v in (("hc_tb", hc_tb), ("act_tb", act_tb), ("hc_dt", hc_dt), ("hist_tb", hist_tb),
              ("delay log1p", np.log1p(dh_ev))):
    gate(evcol(std(v)), f"F27 {nm} (event-level)")
f24 = np.load(f"{FMR}/data/fm_f24_va.npy").astype(np.float64)
gate(std(f24 * std(np.log1p(dh))), "diag f24 x std(log1p delay)")
gate(std(f24), "diag f24 again (already in P5 at 0.07)")
