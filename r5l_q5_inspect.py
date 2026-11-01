"""Q5 inspection: repeat-row counts, row alignment, event grouping (memmap, chunked)."""
import numpy as np
cols = open("data/pt2tsf20_cols.txt").read().split(); ci = cols.index
for pre in ("pt2tsf20_", "pt2tsx24_"):
    print(pre, (np.load(f"data/{pre}Rva.npy") == np.load("data/ovn_Rva.npy")).all())
T = np.load("data/train.npz"); print(list(T.keys()))
E = np.load("data/eval.npz"); print(list(E.keys()))
for nm in ("pt2tsx24_Xtr", "pt2tsx24_Xva", "final_Xtr", "final_Xev"):
    X = np.load(f"data/{nm}.npy", mmap_mode="r"); n = X.shape[0]; c = np.empty(n, np.float32); u = np.empty(n, np.float32)
    for s in range(0, n, 300000):
        c[s:s+300000] = X[s:s+300000, ci("in_hist_cnt")]; u[s:s+300000] = X[s:s+300000, ci("ui_lc")]
    print(nm, X.shape, "rep(hist)", int((c > 0).sum()), "ui_lc>0", int((u > 0).sum()), "both", int(((c>0)&(u>0)).sum()))
R = np.load("data/pt2tsx24_Rtr.npy"); print("Rtr ev groups ok", (T["r_ev"][R].reshape(-1, 10) == T["r_ev"][R][::10, None]).all())
y = np.load("data/pt2tsf20_yva.npy"); X = np.load("data/pt2tsf20_Xva.npy", mmap_mode="r"); c = np.asarray(X[:, ci("in_hist_cnt")])
print("val rep CTR", y[c > 0].mean(), "nonrep", y[c == 0].mean())
