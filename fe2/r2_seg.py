import numpy as np
from sklearn.metrics import roc_auc_score as A
z = np.load("data/r8/pool_r6_rg.npz"); t = np.load("data/train.npz"); f = np.load("fe2/r2_feats.npz"); W = np.load("fe2/r2_w.npz")
rev = t["r_ev"]; clk = t["r_click"]
for n, rows, y, b in (("va", z["va_rowidx"], z["y_va"], np.load("data/r8/box2_PROBE_P5_va.npy")),
                      ("d6", np.load("data/r8/d6/box5_d6_rows.npy"), None, None)):
    if y is None:
        y = clk[rows]
        for v in ("", "_v2", "_v3"):
            bb = np.load(f"data/r8/d6/lev2_d6base{v}.npy"); print("d6 base", v, round(A(y, bb), 5), "wtd", round(A(y, bb, sample_weight=W["w_d6"]), 5))
        b = bb
    w = W[f"w_{n}"]; evs = f[f"{n}_evs"]; k = np.searchsorted(evs, rev[rows])
    print(n, "AUC plain", round(A(y, b), 5), "eval-weighted", round(A(y, b, sample_weight=w), 5))
    npr = f[f"{n}_nprior"][k]; gap = f[f"{n}_gap"][k]; nh = f[f"{n}_nhist"][k]; dl = f[f"{n}_d_last_ev"][k]
    for lab, x, bins in (("nprior", npr, [0, 1, 3, 6, 11, 21, 999]), ("gap", gap, [0, .25, .5, 1, 2, 9]), ("nhist", nh, [0, 1, 3, 6, 11, 20, 21]), ("d_last_ev", np.nan_to_num(dl, nan=-1), [-1, 0, .5, 1, 2, 4, 99])):
        s = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (x >= lo) & (x < hi)
            if m.sum() > 2000 and y[m].sum() > 20: s.append(f"[{lo},{hi}) n{m.mean():.2f} ctr{y[m].mean()*10:.2f} auc{A(y[m], b[m]):.3f}")
        print(" ", n, lab, " | ".join(s))
