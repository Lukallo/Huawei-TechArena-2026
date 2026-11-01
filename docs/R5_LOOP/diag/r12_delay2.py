"""Round 12 C5: why does within-event AUC fall with delay? Controls: h_len 20, u_imp tercile, repeat share."""
import numpy as np
from sklearn.metrics import roc_auc_score
D = "data"
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{D}/luka_v94/data/s4_Rva.npy"); keep = np.isin(mR, sR)
y = np.load(f"{D}/ovn_yva.npy")[keep]; n = len(y); E = n // 10
cols = open(f"{D}/ovn_cols.txt").read().split(); X = np.load(f"{D}/ovn_Xva.npy", mmap_mode="r")
g = lambda c: np.asarray(X[:, cols.index(c)])[keep]
d = g("hrs_since_cut")[::10]; h = g("h_len")[::10]; u = g("u_imp")[::10]; rep = g("in_hist_cnt") > 0
hsl = g("h_since_last_h")[::10]
p = np.load(f"{D}/r6_b_va.npy"); Y = y.reshape(E, 10); P = p.reshape(E, 10); R = rep.reshape(E, 10)
cl = Y.max(1) == 1
def wauc(m):
    idx = np.where(m & cl)[0]
    return np.mean([roc_auc_score(Y[i], P[i]) for i in idx]) if len(idx) > 100 else np.nan, len(idx)
def wauc_nr(m):   # within AUC among non-repeat candidates only, events whose click is a non-repeat
    out = []
    for i in np.where(m & cl)[0]:
        k = ~R[i]
        if Y[i][k].sum() == 1 and k.sum() >= 3: out.append(roc_auc_score(Y[i][k], P[i][k]))
    return (np.mean(out) if len(out) > 100 else np.nan), len(out)
edges = [6, 12, 24, 48]; b = np.digitize(d, edges)
uq = np.quantile(u, [1/3, 2/3])
print("bin | all | h20 | h20 & u_imp top3 | nonrepeat-only | repeat-click share | mean u_imp | mean hrs since last click")
for k in range(5):
    m = b == k
    a = wauc(m); a2 = wauc(m & (h == 20)); a3 = wauc(m & (h == 20) & (u > uq[1])); a4 = wauc_nr(m)
    rs = (Y[m & cl] * R[m & cl]).sum() / cl[m].sum()
    print(f"{([0]+edges)[k]:3d}+ | {a[0]:.4f} ({a[1]}) | {a2[0]:.4f} ({a2[1]}) | {a3[0]:.4f} ({a3[1]}) | {a4[0]:.4f} ({a4[1]}) | {rs:.3f} | {u[m].mean():.0f} | {np.nanmean(np.where(hsl[m] > 1e6, np.nan, hsl[m])):.1f}")
