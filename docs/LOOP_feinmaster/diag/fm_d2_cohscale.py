#!/usr/bin/env python3
"""fm-discoverer D2a (1 Nov night): cohort-level ESTIMATOR checks on the r6_rg pool (VAL_DAY=4, 479,090 rows).
All residuals are probit(rank(blend)) offsets, cross-fit by 4 event folds (seed 0), deltas on the held-out fold vs
the plain blend. < 1.5 GB, ~5 min. Labels used: val labels only to score; pre-C4 train labels for user/item rates.

 (A) blend within-event AUC and has-click rate in a delay-bin x h_len-bin grid, with VAL and EVAL event counts per
     cell (eval delays run to 168 h: the cells tell what the eval delay-48+ cohort is made of and what val can cover).
 (B) per-cohort within/between scale: probit score = event mean + g_c * within-centred part, g_c per cohort
     (h_len bins; u_imp bins; delay bins), others at g = 1. Is the blend's within-slate spread right for light users?
 (C) user has-click propensity: pre-C4 per-user has-click rate (events with a click / events), Beta-smoothed, as an
     event-level residual; plus an over-dispersion test of per-user has-click rates (binomial vs observed variance).
 (D) item prior weight by cohort: pre-C4 item CTR (clicks / impressions, smoothed) and log impressions, within-event
     centred, as a residual with g_c per h_len cohort (does the pool under-weight the item prior at low h_len?).
"""
import sys, time
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + ""))
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score as AUC
from fm_cohorts import load_pool, val_cohorts, within_auc, cohort_vars, T0, DAY

t0 = time.time()
_z = np.load((_FMR + "/data/train.npz"))
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off")}
y, ri, blend, rg = load_pool(); n = len(y); E = n // 10
C4 = T0 + 4 * DAY
coh, cv = val_cohorts(T, ri)
uimp, hl, dh = cv["uimp"], cv["hl"], cv["dh"]
base = AUC(y, blend)
pb = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6))
PB = pb.reshape(E, 10); emean = PB.mean(1, keepdims=True); wc = PB - emean
Y = y.reshape(E, 10); hc = Y.sum(1)
ev_user = T["e_user"][T["r_ev"][ri]].reshape(E, 10)[:, 0]
rng = np.random.default_rng(0); fold = rng.integers(0, 4, E)
print(f"blend global {base:.5f} within {within_auc(blend, y):.5f}; rows {n} events {E} [{time.time()-t0:.0f}s]")

hl_e = hl.reshape(E, 10)[:, 0]; dh_e = dh.reshape(E, 10)[:, 0]; ui_e = uimp.reshape(E, 10)[:, 0]
HB = [(0, 0), (1, 4), (5, 9), (10, 19), (20, 20)]; DB = [(0, 12), (12, 24), (24, 48), (48, 72), (72, 96), (96, 168)]
UB = [(0, 0), (1, 20), (21, 60), (61, 150), (151, 10**9)]
hbin = lambda h: np.searchsorted([1, 5, 10, 20], h, side="right")
dbin = lambda d: np.searchsorted([12, 24, 48, 72, 96], d, side="right")
ubin = lambda u: np.searchsorted([1, 21, 61, 151], u, side="right")

# ---------------- (A) delay x h_len grid, val vs eval counts
Ev = np.load((_FMR + "/data/eval.npz"))
NE = len(Ev["e_user"])
ui_x, hl_x, dh_x = cohort_vars(Ev["e_user"], Ev["e_ts"], Ev["h_off"], np.arange(NE), T0 + 7 * DAY, T["r_user"], T["e_ts"][T["r_ev"]])
print("\n(A) blend within AUC | has-click rate | val events | eval events, per delay bin (rows) x h_len bin (cols)")
print("     h_len:      " + "".join(f"{f'{a}-{b}':>34s}" for a, b in HB))
for di, (a, b) in enumerate(DB):
    cells = []
    for hi in range(len(HB)):
        m = (dbin(dh_e) == di) & (hbin(hl_e) == hi)
        mx = (dbin(dh_x) == di) & (hbin(hl_x) == hi)
        w = within_auc(blend, y, np.repeat(m, 10)) if m.sum() >= 30 else float("nan")
        hr = hc[m].mean() if m.sum() else float("nan")
        cells.append(f"{w:7.4f} {hr:5.3f} {m.sum():6d} {mx.sum():6d}      ")
    print(f"  delay {a:3d}-{b:3d} h " + "".join(cells))
print("  eval events with delay > 72 h: %d (%.1f%%); of those h_len 0: %.1f%%, 1-4: %.1f%%, 5-9: %.1f%%, 10-19: %.1f%%, 20: %.1f%%; u_imp=0: %.1f%%"
      % ((dh_x > 72).sum(), (dh_x > 72).mean() * 100,
         *[(hbin(hl_x[dh_x > 72]) == k).mean() * 100 for k in range(5)], (ui_x[dh_x > 72] == 0).mean() * 100))
print("  val  events with delay 48-72 h: %d; h_len 0: %.1f%%, 1-4: %.1f%%, 5-9: %.1f%%, 10-19: %.1f%%, 20: %.1f%%; u_imp=0: %.1f%%"
      % ((dh_e >= 48).sum(), *[(hbin(hl_e[dh_e >= 48]) == k).mean() * 100 for k in range(5)], (ui_e[dh_e >= 48] == 0).mean() * 100))
# u_imp distribution of eval events by delay bin vs val
print("  mean u_imp by delay bin, val:  " + " ".join(f"{a}-{b}:{ui_e[dbin(dh_e)==i].mean():6.1f}" for i, (a, b) in enumerate(DB) if (dbin(dh_e) == i).any()))
print("  mean u_imp by delay bin, eval: " + " ".join(f"{a}-{b}:{ui_x[dbin(dh_x)==i].mean():6.1f}" for i, (a, b) in enumerate(DB)))
print(f"[{time.time()-t0:.0f}s]")


def heldout(score_fn, grid, groups, name):
    """score_fn(gvec_per_event) -> row scores. Per fold: pick g for each group on the train folds, apply on the held-out
    fold, report mean held-out delta vs the blend and the folds."""
    deltas = []; picks = []
    for f in range(4):
        tr = fold != f; te = fold == f
        gv = np.ones(E)
        for gi in range(groups.max() + 1):
            mg = groups == gi
            best, bg = -1, 1.0
            for g in grid:
                gg = gv.copy(); gg[mg] = g
                s = score_fn(gg); a = AUC(y[np.repeat(tr, 10)], s[np.repeat(tr, 10)])
                if a > best + 1e-9:
                    best, bg = a, g
            gv[mg] = bg
        picks.append(gv[[np.argmax(groups == gi) for gi in range(groups.max() + 1)]].round(2).tolist())
        s = score_fn(gv); m = np.repeat(te, 10)
        deltas.append(AUC(y[m], s[m]) - AUC(y[m], blend[m]))
    d = np.array(deltas)
    print(f"  {name:28s} held-out {d.mean():+.5f} folds {np.round(d, 5).tolist()} ({(d > 0).sum()}/4 > 0); picks per fold {picks}")
    return d.mean()


# ---------------- (B) per-cohort within/between scale
print("\n(B) per-cohort within/between scale g_c (probit blend = event mean + g_c * within-centred), grid 0.6..1.5")
grid = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5]
sc = lambda gv: (emean + gv[:, None] * wc).ravel()
heldout(sc, grid, hbin(hl_e), "g by h_len bin")
heldout(sc, grid, ubin(ui_e), "g by u_imp bin")
heldout(sc, grid, dbin(dh_e), "g by delay bin")
heldout(sc, grid, np.zeros(E, int), "g global (control)")
# full-val (in-sample) curve for the h 1-4 cohort alone, to see the shape
m14 = hbin(hl_e) == 1
print("  in-sample h 1-4 g curve: " + " ".join(f"{g}:{AUC(y, sc(np.where(m14, g, 1.0))) - base:+.5f}" for g in grid))
mnu = ui_e == 0
print("  in-sample new-user g curve: " + " ".join(f"{g}:{AUC(y, sc(np.where(mnu, g, 1.0))) - base:+.5f}" for g in grid))
print(f"[{time.time()-t0:.0f}s]")

# ---------------- (C) user has-click propensity (pre-C4 labels)
print("\n(C) user has-click propensity from pre-C4 events")
ets = T["e_ts"]; pre = ets < C4
ev_click = np.bincount(T["r_ev"], weights=T["r_click"], minlength=len(ets)) > 0
NU = int(max(T["e_user"].max(), Ev["e_user"].max())) + 1
u_ev = np.bincount(T["e_user"][pre], minlength=NU); u_hc = np.bincount(T["e_user"][pre], weights=ev_click[pre], minlength=NU)
p0 = u_hc.sum() / u_ev.sum()
# over-dispersion: users with >= 30 pre-C4 events
mu = u_ev >= 30
rate = u_hc[mu] / u_ev[mu]; binom_var = (p0 * (1 - p0) / u_ev[mu]).mean()
print(f"  pre-C4 events {pre.sum()}, has-click rate {p0:.4f}; users with >= 30 events {mu.sum()}: observed var of rate {rate.var():.5f} "
      f"vs binomial {binom_var:.5f} (ratio {rate.var()/binom_var:.2f}); std of rate {rate.std():.4f}")
for lo, hi in [(5, 9), (10, 19), (20, 29), (30, 49), (50, 99), (100, 10**9)]:
    mm = (u_ev >= lo) & (u_ev <= hi)
    if mm.sum() < 50:
        continue
    r = u_hc[mm] / u_ev[mm]; bv = (p0 * (1 - p0) / u_ev[mm]).mean()
    print(f"    users with {lo}-{hi} events: {mm.sum():6d}, var ratio {r.var()/bv:.2f}, mean rate {r.mean():.4f}")
# split-half reliability: odd vs even pre-C4 events of the same user
pre_idx = np.where(pre)[0]; order = np.argsort(T["e_user"][pre_idx], kind="stable"); pi = pre_idx[order]
pos_in_user = np.arange(len(pi)) - np.searchsorted(T["e_user"][pi], T["e_user"][pi])
for par in (0, 1):
    sel = pi[pos_in_user % 2 == par]
    globals()[f"n{par}"] = np.bincount(T["e_user"][sel], minlength=NU); globals()[f"c{par}"] = np.bincount(T["e_user"][sel], weights=ev_click[sel], minlength=NU)
mm = (n0 >= 15) & (n1 >= 15)
print(f"  split-half correlation of user has-click rate (users with >= 15 events per half, n={mm.sum()}): "
      f"{np.corrcoef(c0[mm]/n0[mm], c1[mm]/n1[mm])[0,1]:.4f}")
# event-level residual on the pool: smoothed user rate (prior strength 20), logit, centred; z = 0 for u_imp = 0 users
K = 20.0
u_rate = (u_hc + K * p0) / (u_ev + K)
z_u = np.log(u_rate / (1 - u_rate)) - np.log(p0 / (1 - p0))
zu_e = z_u[ev_user] * (u_ev[ev_user] > 0)
print(f"  event has-click AUC of smoothed user rate on val events with u_ev>0 (n={(u_ev[ev_user]>0).sum()}): "
      f"{AUC(hc[u_ev[ev_user]>0], zu_e[u_ev[ev_user]>0]):.5f}; of blend logsumexp {AUC(hc, np.log(np.exp(PB).sum(1))):.5f}")
grid_g = [-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
sc_u = lambda gv: (PB + (gv * zu_e)[:, None]).ravel()
heldout(sc_u, grid_g, np.zeros(E, int), "user has-click rate resid")
heldout(sc_u, grid_g, np.minimum(ubin(ui_e), 3), "same, g by u_imp bin")
# also as a residual on the event MEAN only (keep within part) is identical; try user pre-C4 click COUNT (log1p) instead
u_clk = np.bincount(T["r_user"][T["e_ts"][T["r_ev"]] < C4], weights=T["r_click"][T["e_ts"][T["r_ev"]] < C4], minlength=NU)
zc_e = (np.log1p(u_clk[ev_user]) - np.log1p(u_ev[ev_user] * p0)) * (u_ev[ev_user] > 0)
heldout(lambda gv: (PB + (gv * zc_e)[:, None]).ravel(), grid_g, np.zeros(E, int), "user log click excess resid")
print(f"[{time.time()-t0:.0f}s]")

# ---------------- (D) item prior weight by cohort
print("\n(D) item prior (pre-C4 item CTR and log impressions), within-event centred, g_c per h_len cohort")
NI = int(T["r_item"].max()) + 1
rpre = T["e_ts"][T["r_ev"]] < C4
i_imp = np.bincount(T["r_item"][rpre], minlength=NI); i_clk = np.bincount(T["r_item"][rpre], weights=T["r_click"][rpre], minlength=NI)
pi0 = i_clk.sum() / i_imp.sum(); Ki = 50.0
i_ctr = (i_clk + Ki * pi0) / (i_imp + Ki)
it = T["r_item"][ri]
z_ctr = np.log(i_ctr[it]).reshape(E, 10); z_ctr = z_ctr - z_ctr.mean(1, keepdims=True)
z_imp = np.log1p(i_imp[it]).reshape(E, 10); z_imp = z_imp - z_imp.mean(1, keepdims=True)
for nm, zz in (("item CTR", z_ctr), ("item log imp", z_imp)):
    print(f"  {nm}: within AUC all {within_auc(zz.ravel(), y):.4f}, h0 {within_auc(zz.ravel(), y, coh['empty']):.4f}, "
          f"h1-4 {within_auc(zz.ravel(), y, coh['h1_4']):.4f}, new user {within_auc(zz.ravel(), y, coh['new_user']):.4f}, "
          f"h20 {within_auc(zz.ravel(), y, np.repeat(hl_e == 20, 10)):.4f}")
    heldout(lambda gv, zz=zz: (PB + gv[:, None] * zz).ravel(), grid_g, hbin(hl_e), f"{nm} resid, g by h_len")
    heldout(lambda gv, zz=zz: (PB + gv[:, None] * zz).ravel(), grid_g, np.zeros(E, int), f"{nm} resid, global")
print(f"done [{time.time()-t0:.0f}s]")
