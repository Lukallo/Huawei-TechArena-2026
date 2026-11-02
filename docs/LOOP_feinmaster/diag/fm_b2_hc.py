"""fm-bomb-2 H1: is per-user has-click (no-click utility c_u) a real trait, and does A1 lean on it?
Facts: (a) split-half reliability of per-user P(any) (days 0-3 vs 4-6), (b) over-dispersion vs binomial,
(c) A1 event-level level vs pre-C4 user has-click rate, (d) global (uncentred) gate: s0 + g * z_user, and an
event-level partial-out: s0 - g * (event mean of s0 explained by z_user). Leak-free: pre-C4 labels only for z_user.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np
from fm_d3_common import Gate, load_a1, say, T0, DAY
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in ("r_click", "e_user", "e_ts", "r_ev")}
NU = 54456; C = T0 + 4 * DAY
a = T["r_click"].reshape(-1, 10).max(1).astype(float); u = T["e_user"]; t = T["e_ts"]
for lo, hi, tag in ((0, 3, "d0-2"), (3, 4, "d3")):
    pass
h1 = t < T0 + 3 * DAY; h2 = (t >= T0 + 3 * DAY) & (t < C)
n1 = np.bincount(u[h1], minlength=NU); a1 = np.bincount(u[h1], a[h1], minlength=NU)
n2 = np.bincount(u[h2], minlength=NU); a2 = np.bincount(u[h2], a[h2], minlength=NU)
for k in (3, 5, 10):
    m = (n1 >= k) & (n2 >= k)
    say(f"split-half (d0-2 vs d3) corr of user P(any), both >= {k} events: users {m.sum()} r {np.corrcoef(a1[m]/n1[m], a2[m]/n2[m])[0,1]:+.4f}")
pre = t < C; n = np.bincount(u[pre], minlength=NU); s = np.bincount(u[pre], a[pre], minlength=NU)
m = n >= 10; p = s[m] / n[m]
say(f"users >=10 pre-C4 events {m.sum()}: sd P(any) {p.std():.4f}, binomial {np.sqrt((p*(1-p)/n[m]).mean()):.4f}, excess sd {np.sqrt(max(p.var()-(p*(1-p)/n[m]).mean(),0)):.4f}")
y, ri, blend, s0 = load_a1()
eu = T["e_user"][T["r_ev"][ri]]
P = a[pre].mean(); K = 20.0
pu = (s[eu] + K * P) / (n[eu] + K); z = np.log(pu / (1 - pu)); z = (z - z.mean()) / z.std()
ev_s0 = s0.reshape(-1, 10); lse = np.log(np.exp(ev_s0).sum(1))
yy = y.reshape(-1, 10).max(1); zz = z.reshape(-1, 10)[:, 0]
say(f"corr(event logsumexp A1, z_user) {np.corrcoef(lse, zz)[0,1]:+.4f}; corr(event has-click, z_user) {np.corrcoef(yy, zz)[0,1]:+.4f}; corr(has-click, lse) {np.corrcoef(yy, lse)[0,1]:+.4f}")
G = Gate(y, s0, len(y) // 10)
G.one(np.random.default_rng(1).standard_normal(len(y)) * 0 + np.repeat(np.random.default_rng(2).standard_normal(len(y)//10), 10), "noise control (event-level)")
G.one(z, "z_user pre-C4 has-click (global, uncentred)")
# partial out the part of A1's event level explained by z_user
b = np.polyfit(zz, lse, 1)[0]
G.one(np.repeat(b * zz, 10) / (np.abs(b) + 1e-12), "partial-out direction b*z (sign of b)")
