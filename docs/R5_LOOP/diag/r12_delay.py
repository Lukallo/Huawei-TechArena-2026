"""Discoverer round 12, part C: the delay cohort. Eval has 9.4% of events at delay > 72 h, which VAL_DAY=4 can't contain.
  C1 val: per delay bin, has-click rate, calibrated predicted P(any) (isotonic of the rank blend, summed), within AUC
  C2 eval: per delay bin, mean predicted P(any) (same isotonic map applied to the eval rank blend) and slate stats
  C3 training rows: range of hrs_since_cut seen by the final GBDT (strided sample of final_Xtr)
  C4 counterfactual on val: shift the P(any) of the 48-72 h bin by a factor and see what global AUC does
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

D = "data"
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{D}/luka_v94/data/s4_Rva.npy")
keep = np.isin(mR, sR)
y = np.load(f"{D}/ovn_yva.npy")[keep]; n = len(y); E = n // 10
cols = open(f"{D}/ovn_cols.txt").read().split(); ci = cols.index("hrs_since_cut")
Xv = np.load(f"{D}/ovn_Xva.npy", mmap_mode="r"); Xe = np.load(f"{D}/final_Xev.npy", mmap_mode="r")
dv = np.asarray(Xv[:, ci])[keep][::10]; de = np.asarray(Xe[:, ci])[::10]
pv = np.load(f"{D}/r6_b_va.npy"); pe = np.load(f"{D}/r6_b_ev.npy")
iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=0.999).fit(pv, y)
qv = iso.predict(pv); qe = iso.predict(rankdata_e := (np.argsort(np.argsort(pe)) + 1) / (len(pe) + 1))
ye = y.reshape(E, 10).max(1); Sv = qv.reshape(E, 10).sum(1); Se = qe.reshape(-1, 10).sum(1)
edges = [6, 12, 24, 48, 72, 96, 120, 144]
bv = np.digitize(dv, edges); be = np.digitize(de, edges)
print("bin  | val n  hasclick  predS   evAUC  withinAUC | eval n  predS  mean-rank")
Y = y.reshape(E, 10); P = pv.reshape(E, 10)
for b in range(len(edges) + 1):
    m = bv == b; me = be == b
    lo = ([0] + edges)[b]
    if m.sum() > 50:
        cl = m & (ye == 1)
        wa = np.mean([roc_auc_score(Y[i], P[i]) for i in np.where(cl)[0][:4000]])
        ea = roc_auc_score(ye[m], Sv[m])
        s = f"{lo:4d}+ | {m.sum():6d}  {ye[m].mean():.4f}  {Sv[m].mean():.4f}  {ea:.4f}  {wa:.4f}"
    else:
        s = f"{lo:4d}+ | {'-':>6s}"
    print(s + f" | {me.sum():6d}  {Se[me].mean():.4f}  {pe.reshape(-1, 10)[me].mean():.4f}")
# C3 training range of hrs_since_cut in the final GBDT matrix (strided rows)
try:
    Xt = np.load(f"{D}/final_Xtr.npy", mmap_mode="r")
    idx = np.arange(0, Xt.shape[0], 97)
    h = np.asarray(Xt[idx, ci])
    print(f"final_Xtr rows {Xt.shape[0]}: hrs_since_cut q50 {np.median(h):.1f} q99 {np.quantile(h, .99):.1f} max {h.max():.1f}")
    Xo = np.load(f"{D}/ovn_Xtr.npy", mmap_mode="r"); idx = np.arange(0, Xo.shape[0], 97)
    h = np.asarray(Xo[idx, ci])
    print(f"ovn_Xtr rows {Xo.shape[0]}: hrs_since_cut q50 {np.median(h):.1f} q99 {np.quantile(h, .99):.1f} max {h.max():.1f}")
except Exception as e:
    print("C3 skipped:", e)
# C4: multiply calibrated q of events with delay >= 48 h by f
base = roc_auc_score(y, qv + 1e-9 * pv)
for lo in (24, 48):
    for f in (0.8, 0.9, 1.1, 1.25):
        mult = np.where(np.repeat(dv >= lo, 10), f, 1.0)
        print(f"C4 delay>={lo} x{f}: global {roc_auc_score(y, qv * mult + 1e-9 * pv) - base:+.5f}")
