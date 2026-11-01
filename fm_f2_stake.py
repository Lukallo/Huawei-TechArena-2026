#!/usr/bin/env python3
"""F2 (loop-feinmaster): cohort stake table. What can a weak-cohort specialist be worth in GLOBAL AUC on the r6_rg
blend (VAL_DAY=4, 479,090 pool rows)? Diagnostic only, nothing fitted. < 1 GB, ~2 min.

Per cohort (new user / empty / h 1-4 / delay >= 48 h, plus cold = new_user | empty):
 (a) share of positives, negatives, pos-neg pairs touching the cohort;
 (b) within-event oracle on the cohort's click events only (clicked row -> event max), global delta;
 (c) has-click oracle on the cohort only: (c1) its no-click events to the bottom; (c2) also its click events to the top;
 (d) realistic ceilings: (d1) within-only: probit(blend) + a*(y-0.1) inside the cohort's click events with a set so
     the cohort within-event AUC reaches the overall 0.80516; (d2) cohort-row AUC raised to the overall 0.81747 with
     probit(blend) + a*y on cohort rows. Global delta for each.
Eval-side shares (eval.npz vs train impressions < 27 Jan) so val stakes can be re-weighted to eval.
Decision rule (QUEUE F2): cohort with (d) < +0.00010 closed for specialists; F3 runs only if the empty/new-user
ceiling >= +0.00020.
"""
import time
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score as AUC
from fm_cohorts import load_pool, val_cohorts, within_auc, cohort_vars, T0, DAY

t0 = time.time()
_z = np.load("data/train.npz"); T = {k: _z[k] for k in ("r_ev", "r_user", "e_user", "e_ts", "h_off")}
y, ri, blend, rg = load_pool(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri)
coh["cold"] = coh["new_user"] | coh["empty"]
base = AUC(y, blend); base_w = within_auc(blend, y)
print(f"blend global {base:.5f} within {base_w:.5f}; rows {n} events {E} [{time.time()-t0:.0f}s]")
pb = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6))
Y = y.reshape(E, 10); hc = Y.sum(1); hcr = np.repeat(hc, 10)
P = int(y.sum()); N = n - P; tot = P * N


def bisect(f, target, lo=0.0, hi=20.0, it=40):
    if f(hi) < target:
        return hi
    for _ in range(it):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return hi


print(f"\n{'cohort':9s} {'ev':>6s} {'ev%':>6s} {'pos%':>6s} {'neg%':>6s} {'pair%':>6s} {'cohAUC':>7s} {'within':>7s} "
      f"{'(b)wiOr':>8s} {'(c1)ncB':>8s} {'(c2)hcO':>8s} {'(d1)wi':>8s} {'(d2)coh':>8s}")
res = {}
for c, m in coh.items():
    if c == "all":
        continue
    me = m.reshape(E, 10)[:, 0]
    p_c = int(y[m].sum()); n_c = int(m.sum() - p_c)
    pairs = p_c * N + n_c * P - p_c * n_c                       # pairs with at least one end in the cohort
    a_c = AUC(y[m], blend[m]); w_c = within_auc(blend, y, m)
    # (b) within oracle, cohort click events only (rank space as fm_d1_between.py)
    B = blend.reshape(E, 10).copy(); top = B.max(1)
    for e in np.where(me & (hc == 1))[0]:
        B[e, np.argmax(Y[e])] = top[e] + 1e-6
    d_b = AUC(y, B.ravel()) - base
    # (c) has-click oracle restricted to the cohort
    s1 = blend - 10 * (m & (hcr == 0)); d_c1 = AUC(y, s1) - base
    s2 = s1 + 10 * (m & (hcr == 1)); d_c2 = AUC(y, s2) - base
    # (d1) within-only lift in cohort click events to the overall within AUC
    mc = m & (hcr == 1); lift = (y - 0.1) * mc
    a1 = bisect(lambda a: within_auc(pb + a * lift, y, m), base_w)
    d_d1 = AUC(y, pb + a1 * lift) - base
    # (d2) cohort rows' AUC up to the overall global AUC
    a2 = bisect(lambda a: AUC(y[m], pb[m] + a * y[m]), base)
    d_d2 = AUC(y, pb + a2 * y * m) - base
    res[c] = (d_d1, d_d2)
    print(f"{c:9s} {me.sum():6d} {me.mean()*100:6.2f} {p_c/P*100:6.2f} {n_c/N*100:6.2f} {pairs/tot*100:6.2f} "
          f"{a_c:7.4f} {w_c:7.4f} {d_b:+8.5f} {d_c1:+8.5f} {d_c2:+8.5f} {d_d1:+8.5f} {d_d2:+8.5f}", flush=True)
print(f"[{time.time()-t0:.0f}s]")

# eval-side shares: eval users' train impressions (< 27 Jan = all train rows), eval history, delay from T0 + 7 d
Ev = np.load("data/eval.npz")
eu = Ev["e_user"]; NE = len(eu)
uimp_e, hl_e, dh_e = cohort_vars(eu, Ev["e_ts"], Ev["h_off"], np.arange(NE), T0 + 7 * DAY, T["r_user"], T["e_ts"][T["r_ev"]])
ecoh = {"new_user": uimp_e == 0, "empty": hl_e == 0, "h1_4": (hl_e >= 1) & (hl_e <= 4), "delay48": dh_e >= 48}
ecoh["cold"] = ecoh["new_user"] | ecoh["empty"]
print(f"\neval events {NE}; delay range {dh_e.min():.1f}-{dh_e.max():.1f} h (val {cv['dh'].min():.1f}-{cv['dh'].max():.1f} h)")
print(f"{'cohort':9s} {'val ev%':>8s} {'eval ev%':>8s} {'ratio':>6s} {'(d1) eval-wt':>12s} {'(d2) eval-wt':>12s}")
for c in res:
    vs = coh[c].reshape(E, 10)[:, 0].mean(); es = ecoh[c].mean(); r = es / vs
    print(f"{c:9s} {vs*100:8.2f} {es*100:8.2f} {r:6.2f} {res[c][0]*r:+12.5f} {res[c][1]*r:+12.5f}")

print("\ndecision rule: closed for specialists if (d) < +0.00010 (using max of d1, d2):")
for c, (d1, d2) in res.items():
    print(f"  {c:9s} d1 {d1:+.5f} d2 {d2:+.5f} -> {'OPEN' if max(d1, d2) >= 1e-4 else 'CLOSED'}")
cold = max(res["empty"][0], res["new_user"][0], res["cold"][0])
print(f"F3 gate: empty/new-user/cold within-only ceiling (d1) max {cold:+.5f} -> F3 {'RUNS' if cold >= 2e-4 else 'DEAD'} "
      f"(d2 max {max(res['empty'][1], res['new_user'][1], res['cold'][1]):+.5f})")
print(f"done [{time.time()-t0:.0f}s]")
