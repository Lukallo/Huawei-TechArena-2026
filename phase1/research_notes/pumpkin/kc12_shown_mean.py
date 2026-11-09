# P1 pre-test: does the (decayed) mean of ALL items shown to a user add to the click Rocchio for predicting FUTURE clicks?
import sys, numpy as np
from sklearn.linear_model import Ridge
D = sys.argv[1]; V = np.load(f"{D}/sphfit_c1737936000_k24_r172.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets, eu = T["e_ts"], T["e_user"]
NE = len(ets); ehas = np.bincount(rev, weights=rc, minlength=NE) > 0
Ec = np.zeros((NE, 8)); np.add.at(Ec, rev[rc], V[ri[rc]])
Es = np.zeros((NE, 8)); np.add.at(Es, rev[~rc], V[ri[~rc]])          # skipped
Ea = np.zeros((NE, 8)); np.add.at(Ea, rev, V[ri]); Ea /= 10            # mean of all 10 shown
o = np.lexsort((ets, eu)); eu_o = eu[o]
starts = np.r_[0, np.flatnonzero(np.diff(eu_o)) + 1]; ends = np.r_[starts[1:], len(eu_o)]
rng = np.random.default_rng(0)
cos = lambda P, Y: (np.einsum("ij,ij->i", P, Y) / (np.linalg.norm(P, axis=1) * np.linalg.norm(Y, axis=1) + 1e-12))
for k in (1, 2, 3, 5):
    R, SM, SMd, Y, NEV = [], [], [], [], []
    for s, e in zip(starts, ends):
        evs = o[s:e]; ck = np.flatnonzero(ehas[evs])
        if len(ck) < k + 3: continue
        cut = ck[k - 1] + 1; pre, fut = evs[:cut], evs[cut:]
        R.append(Ec[pre].sum(0) - 0.03 * Es[pre].sum(0)); SM.append(Ea[pre].mean(0))
        w = 0.5 ** ((cut - 1 - np.arange(cut)) / 3.0); SMd.append((Ea[pre] * w[:, None]).sum(0) / w.sum())
        Y.append(Ec[fut].sum(0) / max(1, len(fut))); NEV.append(cut)
    R, SM, SMd, Y = map(np.array, (R, SM, SMd, Y)); n = len(R); idx = rng.permutation(n); tr, te = idx[: n // 2], idx[n // 2:]
    Yn = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
    def fit(X):
        m = Ridge(alpha=1.0).fit(X[tr], Yn[tr]); return cos(m.predict(X[te]), Y[te]).mean()
    base = cos(R[te], Y[te]).mean()
    print(f"k={k}: n={n:,} mean events {np.mean(NEV):.1f} | Rocchio {base:.4f} | ridge[R] {fit(R):.4f} | ridge[R,shown-mean] {fit(np.c_[R, SM]):.4f} | ridge[R,decayed shown-mean hl3] {fit(np.c_[R, SMd]):.4f} | shown-mean alone {cos(SM[te], Y[te]).mean():+.4f} | ‖shown-mean‖ {np.linalg.norm(SM,axis=1).mean():.3f}")
