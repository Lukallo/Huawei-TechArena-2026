#!/usr/bin/env python3
"""F3 (loop-feinmaster): cold-cohort item appeal. Per item, click share among SHORT-HISTORY users' impressions in
train events strictly before C4 = T0 + 4 d, Beta-smoothed to the subset CTR with prior strength 50; z = log(appeal).
Variants of the "cold" definition of the source events: h_len <= 2, h_len <= 4, h_len <= 2 & prior impressions <= 10;
control: all events (plain item CTR).
Target cohorts on the pool rows (VAL_DAY=4): empty, new_user, cold = empty | new_user, h <= 2, h <= 4.
 (i) standalone cohort AUC / within-event AUC of z vs the blend;
 (ii) residual gate: probit(rank(blend)) + g * z_c with z_c = z centered within event on cohort rows, 0 elsewhere;
      g fitted on one event half (grid), scored on the other, 2 repeats x 2 halves (fm_gate's fold layout, seed 0);
      also an uncentered version (adds the between-event part).
Writes data/fm_f3_va.npy for the best variant (OOF probit(blend) + g*z_c), RVA data/fm_pool_rva.npy. < 1 GB.
"""
import time
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score as AUC
from fm_cohorts import load_pool, val_cohorts, within_auc, cohort_table, T0, DAY

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
C4 = T0 + 4 * DAY; NI = 50000
_z = np.load("data/train.npz"); T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off")}
y, ri, blend, rg = load_pool(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri)
hl_p = cv["hl"]
coh = {"all": coh["all"], "empty": coh["empty"], "new_user": coh["new_user"], "cold": coh["empty"] | coh["new_user"],
       "h_le2": hl_p <= 2, "h_le4": hl_p <= 4, "h1_4": coh["h1_4"], "delay48": coh["delay48"]}

# source events strictly before C4; per-event history length and prior impressions of the user
eu, ets = T["e_user"], T["e_ts"]; ehl = np.diff(T["h_off"])
o = np.lexsort((ets, eu)); prior = np.zeros(len(eu), np.int64)
first = np.r_[True, eu[o][1:] != eu[o][:-1]]
grp = np.cumsum(first) - 1; start = np.flatnonzero(first)
prior[o] = 10 * (np.arange(len(o)) - start[grp])                # impressions of the user in earlier train events
ev_pre = ets < C4
rev = T["r_ev"]; rpre = ev_pre[rev]
src = {"h_le2": ehl <= 2, "h_le4": ehl <= 4, "h_le2_imp10": (ehl <= 2) & (prior <= 10), "all": np.ones(len(eu), bool)}
Z = {}
for nm, em in src.items():
    m = rpre & em[rev]
    imp = np.bincount(T["r_item"][m], minlength=NI).astype(float)
    clk = np.bincount(T["r_item"][m], weights=T["r_click"][m], minlength=NI)
    ctr = clk.sum() / imp.sum(); a = 50.0
    app = (clk + a * ctr) / (imp + a)
    Z[nm] = np.log(app)[T["r_item"][ri]]
    say(f"source {nm:12s}: rows {m.sum():,}, clicks {int(clk.sum()):,}, CTR {ctr:.4f}, items with >= 50 imps {(imp >= 50).sum():,}")
c = np.corrcoef(np.column_stack([Z[k] for k in Z]).T)
print("corr of log-appeal on pool rows:", {f"{a}-{b}": round(c[i, j], 3) for i, a in enumerate(Z) for j, b in enumerate(Z) if i < j})

print("\n(i) standalone: cohort AUC / within-event AUC")
for line in cohort_table(y, {"blend": blend, **{k: Z[k] for k in Z}}, coh):
    print("   ", line)

off = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6))
rng = np.random.default_rng(0); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
G = np.r_[-1.0:1.01:0.05]


def gate(z, cm, centered):
    zz = z.reshape(E, 10)
    if centered:
        zz = zz - zz.mean(1, keepdims=True)
    zz = (zz.ravel() / (zz.ravel()[cm].std() + 1e-12)) * cm
    d, gs, oof = [], [], np.zeros(n)
    for tr in halves:
        te = ~tr
        g = max(G, key=lambda g: AUC(y[tr], off[tr] + g * zz[tr]))
        d.append(AUC(y[te], off[te] + g * zz[te]) - AUC(y[te], off[te])); gs.append(round(float(g), 2))
        oof[te] += (off[te] + g * zz[te]) / 2                     # each row is in a test half once per repeat
    return np.array(d), gs, oof


print("\n(ii) residual gate probit(rank(blend)) + g*z on cohort rows; held-out delta, folds, chosen g")
best = (-1, None, None)
for zn in Z:
    for cn in ("empty", "new_user", "cold", "h_le2", "h_le4"):
        for cen in (True, False):
            d, gs, oof = gate(Z[zn], coh[cn], cen)
            tag = f"{zn:12s} on {cn:8s} {'centered' if cen else 'raw     '}"
            print(f"  {tag} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) g {gs}", flush=True)
            if d.mean() > best[0]:
                best = (d.mean(), tag, oof)
noise = rng.normal(size=n)
for cn in ("cold", "h_le4"):
    d, gs, _ = gate(noise, coh[cn], True)
    print(f"  {'noise':12s} on {cn:8s} centered {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) g {gs}")
print(f"\nbest: {best[1]} {best[0]:+.6f}")
np.save("data/fm_f3_va.npy", best[2])
print("cohort breakdown, best OOF vs blend:")
for line in cohort_table(y, {"blend": blend, "f3best": best[2]}, coh):
    print("   ", line)
say("wrote data/fm_f3_va.npy")
