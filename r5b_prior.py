"""Are users / items uniform on S^7? If they cluster, an empirical-Bayes prior shrinks sparse users toward the
structure (the round-5 'no shrinkage target' argument assumed uniformity). Heavy users' Rocchio directions and
popular items' sphere vectors vs uniform nulls of the same size: second-moment eigenvalues and kNN cosine."""
import numpy as np, torch
DAY, T0 = 86400, 1737331200; c = T0 + 7 * DAY; NU, NI = 54456, 50000; rng = np.random.default_rng(0)
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
unit = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
V = unit(np.load(f"data/sphfit_c{T0 + 6 * DAY}_k14_prod.npy"))
eu = T["e_user"]; nE = len(T["e_ts"]); h_ev = np.repeat(np.arange(nE), np.diff(T["h_off"]))
hu = np.r_[eu[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]]
hi = np.r_[T["h_item"], E["h_item"]]
key = np.unique(hu.astype(np.int64) * NI + hi); Lu, Li = key // NI, key % NI
Q = np.zeros((NU, 8)); np.add.at(Q, Lu, V[Li]); n = np.bincount(Lu, minlength=NU)
imp = np.bincount(T["r_item"], minlength=NI)
def knn(X, k=10):
    Xt = torch.as_tensor(X, dtype=torch.float32); out = []
    for s in range(0, len(Xt), 4000):
        S = Xt[s:s + 4000] @ Xt.T; S[torch.arange(len(S)), torch.arange(s, s + len(S))] = -2
        out.append(S.topk(k, 1).values.mean(1))
    return float(torch.cat(out).mean())
def report(name, X):
    X = unit(X); ev = np.sort(np.linalg.eigvalsh(X.T @ X / len(X)))[::-1]
    Z = unit(rng.standard_normal(X.shape)); m = X.mean(0)
    print(f"{name:28s} n={len(X):6d} |mean| {np.linalg.norm(m):.3f} eig {np.round(ev, 3).tolist()}  kNN10 cos {knn(X):.4f} (uniform {knn(Z):.4f})")
for th in (30, 60):
    report(f"users with >= {th} clicks", Q[n >= th])
for th in (300, 600):
    report(f"items with >= {th} impressions", V[imp >= th])
report("all items", V)
