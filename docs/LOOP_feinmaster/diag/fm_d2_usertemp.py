#!/usr/bin/env python3
"""fm-discoverer D2c (1 Nov night): (1) is there a USER-SPECIFIC CHOICE TEMPERATURE? fm_d2_cohscale.out (C) found a strong
user has-click propensity (over-dispersion x4.4, split-half r 0.625), already in the blend as an event-level signal.
If high-propensity users also choose more sharply within the slate, the within-centred part of the blend should be
scaled per user: within AUC of the blend by user-rate quintile at fixed h_len, and a held-out g by user-rate bin.
(2) within AUC of h 1-4 events by u_imp bin (how much the skips add; what u_imp = 0 users lack).
(3) eval-side extrapolation check of the pool: blend log-sum-exp by delay bin x h_len bin on the EVAL scores
(ev_<fam> in the pool), 0-168 h, against the far-split has-click rates (fm_d2_delayhc.out) as a label-free proxy.
< 1 GB, ~2 min.
"""
import sys, time
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + ""))
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
from fm_cohorts import load_pool, val_cohorts, within_auc, cohort_vars, T0, DAY, W0, POOL

t0 = time.time()
_z = np.load((_FMR + "/data/train.npz"))
T = {k: _z[k] for k in ("r_ev", "r_user", "r_click", "e_user", "e_ts", "h_off")}
y, ri, blend, rg = load_pool(); n = len(y); E = n // 10
C4 = T0 + 4 * DAY
coh, cv = val_cohorts(T, ri)
base = AUC(y, blend)
pb = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6)); PB = pb.reshape(E, 10); emean = PB.mean(1, keepdims=True); wc = PB - emean
Y = y.reshape(E, 10); hc = Y.sum(1)
ev_idx = T["r_ev"][ri].reshape(E, 10)[:, 0]; ev_user = T["e_user"][ev_idx]
rng = np.random.default_rng(0); fold = rng.integers(0, 4, E)
hl_e = cv["hl"].reshape(E, 10)[:, 0]; dh_e = cv["dh"].reshape(E, 10)[:, 0]; ui_e = cv["uimp"].reshape(E, 10)[:, 0]
hbin = lambda h: np.searchsorted([1, 5, 10, 20], h, side="right")
NU = int(T["e_user"].max()) + 1
ets = T["e_ts"]; pre = ets < C4
ev_click = np.bincount(T["r_ev"], weights=T["r_click"], minlength=len(ets)) > 0
u_ev = np.bincount(T["e_user"][pre], minlength=NU); u_hc = np.bincount(T["e_user"][pre], weights=ev_click[pre], minlength=NU)
p0 = u_hc.sum() / u_ev.sum()
urate = ((u_hc + 20 * p0) / (u_ev + 20))[ev_user]; uev = u_ev[ev_user]


def heldout(score_fn, grid, groups, name):
    deltas, picks = [], []
    for f in range(4):
        tr = fold != f; te = fold == f; gv = np.ones(E)
        for gi in range(groups.max() + 1):
            mg = groups == gi; best, bg = -1, 1.0
            for g in grid:
                gg = gv.copy(); gg[mg] = g; s = score_fn(gg); m = np.repeat(tr, 10)
                a = AUC(y[m], s[m])
                if a > best + 1e-9:
                    best, bg = a, g
            gv[mg] = bg
        picks.append([gv[np.argmax(groups == gi)] for gi in range(groups.max() + 1)])
        s = score_fn(gv); m = np.repeat(te, 10); deltas.append(AUC(y[m], s[m]) - AUC(y[m], blend[m]))
    d = np.array(deltas)
    print(f"  {name:30s} held-out {d.mean():+.5f} folds {np.round(d, 5).tolist()} ({(d > 0).sum()}/4 > 0); picks {np.round(picks, 2).tolist()}")


print(f"blend global {base:.5f} [{time.time()-t0:.0f}s]")
print("\n(1) user choice temperature: blend within AUC by user has-click-rate quintile (users with >= 10 pre-C4 events) x h_len bin")
m10 = uev >= 10
q = np.full(E, -1); q[m10] = np.minimum((rankdata(urate[m10]) - 1) * 5 // m10.sum(), 4).astype(int)
print("  rate quintile: n events | mean rate | has-click | within AUC all | h1-4 | h5-9 | h10-19 | h20")
for k in range(5):
    m = q == k
    cells = [within_auc(blend, y, np.repeat(m & (hbin(hl_e) == hb), 10)) for hb in range(1, 5)]
    print(f"    q{k}: {m.sum():6d} | {urate[m].mean():.3f} | {hc[m].mean():.3f} | {within_auc(blend, y, np.repeat(m, 10)):.4f} | " + " | ".join(f"{c:.4f}" for c in cells))
grid = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35]
sc = lambda gv: (emean + gv[:, None] * wc).ravel()
heldout(sc, grid, q + 1, "g by user-rate quintile (+1 = <10 ev)")
# does the user's rate interact with the within part in a finer way: g = 1 + a * (logit rate - mean), a cross-fit
zr = (np.log(urate / (1 - urate)) - np.log(p0 / (1 - p0))) * m10
for a in (-0.3, -0.15, 0.15, 0.3):
    s = (emean + (1 + a * zr)[:, None] * wc).ravel()
    print(f"    in-sample g = 1 + {a:+.2f} * (logit user rate - mean): {AUC(y, s) - base:+.5f}")

print("\n(2) h 1-4 events: blend within AUC and has-click by u_imp bin (skips available to the models)")
for lo, hi in [(0, 0), (1, 20), (21, 60), (61, 150), (151, 10**9)]:
    m = (hbin(hl_e) == 1) & (ui_e >= lo) & (ui_e <= hi)
    print(f"    u_imp {lo}-{hi}: {m.sum():5d} events, within {within_auc(blend, y, np.repeat(m, 10)):.4f}, has-click {hc[m].mean():.3f}, "
          f"mean delay {dh_e[m].mean():.1f} h")
for lo, hi in [(0, 0), (1, 20), (21, 60), (61, 150), (151, 10**9)]:
    m = (hbin(hl_e) == 2) & (ui_e >= lo) & (ui_e <= hi)
    print(f"    [h5-9] u_imp {lo}-{hi}: {m.sum():5d} events, within {within_auc(blend, y, np.repeat(m, 10)):.4f}, has-click {hc[m].mean():.3f}")

print("\n(3) eval-side extrapolation: pool blend log-sum-exp(probit) by delay bin x h_len bin, EVAL scores (label-free)")
z = np.load(POOL); Ev = np.load((_FMR + "/data/eval.npz"))
rk = lambda v: rankdata(v) / len(v)
eb = rk(sum(W0[k] * rk(z[f"ev_{k}"]) for k in W0))
pos = {r: i for i, r in enumerate(Ev["r_rowid"])}
idx = np.array([pos[r] for r in z["ev_rowid"]])          # pool eval row -> eval.npz row
NE = len(Ev["e_user"]); evrow_ev = Ev["r_ev"][idx]
assert (np.bincount(evrow_ev, minlength=NE) == 10).all()
PBe = np.full((NE, 10), np.nan); cnt = np.zeros(NE, int)
pbe = norm.ppf(np.clip(eb, 1e-6, 1 - 1e-6))
order = np.argsort(evrow_ev, kind="stable"); PBe = pbe[order].reshape(NE, 10)
lse_e = np.log(np.exp(PBe).sum(1))
ui_x, hl_x, dh_x = cohort_vars(Ev["e_user"], Ev["e_ts"], Ev["h_off"], np.arange(NE), T0 + 7 * DAY, T["r_user"], T["e_ts"][T["r_ev"]])
lse_v = np.log(np.exp(PB).sum(1))
DB = [(0, 12), (12, 24), (24, 48), (48, 72), (72, 96), (96, 120), (120, 168)]
print("  rows: h_len bin; cells: eval lse mean (n) per delay bin; VAL lse mean in brackets for the bins val has")
for k in range(5):
    cells = []
    for a, b in DB:
        mx = (hbin(hl_x) == k) & (dh_x >= a) & (dh_x < b); mv = (hbin(hl_e) == k) & (dh_e >= a) & (dh_e < b)
        cells.append(f"{a}-{b}h {lse_e[mx].mean():.3f}({mx.sum()})" + (f"[{lse_v[mv].mean():.3f}]" if mv.sum() else ""))
    print(f"    h{k}: " + " ".join(cells))
print("  eval event-mean probit of the blend by delay bin (all h_len): " + " ".join(f"{a}-{b}h {PBe.mean(1)[(dh_x>=a)&(dh_x<b)].mean():+.3f}" for a, b in DB))
print("  eval within-event spread (std of probit within event) by delay bin: " + " ".join(f"{a}-{b}h {PBe.std(1)[(dh_x>=a)&(dh_x<b)].mean():.3f}" for a, b in DB))
print("  val  within-event spread by delay bin: " + " ".join(f"{a}-{b}h {PB.std(1)[(dh_e>=a)&(dh_e<b)].mean():.3f}" for a, b in DB[:4]))
print(f"done [{time.time()-t0:.0f}s]")
