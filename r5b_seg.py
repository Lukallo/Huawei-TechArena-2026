"""Real vs calibrated twin (beta 5.75), same pipeline (ovn_*): AUC by segment. A segment where real falls behind
the twin marks generator structure the twin (pure 8-D MNL) lacks."""
import numpy as np
from sklearn.metrics import roc_auc_score as A
cols = open("data/ovn_cols.txt").read().split()
for d in ("data", "data/twin_b5.75"):
    R = np.load(f"{d}/ovn_Rva.npy"); y = np.load(f"{d}/ovn_yva.npy"); p = np.load(f"{d}/ovn_pva_lgb.npy")
    X = np.load(f"{d}/ovn_Xva.npy", mmap_mode="r")
    n = len(y) // 10; Y = y.reshape(n, 10); P = p.reshape(n, 10); has = Y.max(1)
    out = [f"{d:16s} global {A(y, p):.4f} event {A(has, P.sum(1)):.4f} ctr {y.mean():.4f} has {has.mean():.3f}"]
    for f, qs in (("h_len", [0, 5, 12, 20.5]), ("u_imp", None), ("i_imp", None), ("hrs_since_cut", None)):
        v = np.asarray(X[:, cols.index(f)]); 
        q = qs if qs else np.quantile(v, [0, .25, .5, .75, 1])
        seg = []
        for a, b in zip(q[:-1], q[1:]):
            m = (v >= a) & (v <= b) if b == q[-1] else (v >= a) & (v < b)
            seg.append(f"{A(y[m], p[m]):.3f}" if 0 < y[m].sum() < m.sum() else "na")
        out.append(f"   {f:14s} q={np.round(q,1).tolist()} AUC {seg}")
    print("\n".join(out))
