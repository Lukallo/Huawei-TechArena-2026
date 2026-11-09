# For users with k=1,2,3 clicked events: what weight on the unclicked items (same slate vs no-click slates) best aligns
# the taste direction with the user's FUTURE clicks? Measures the evidence value of skips for thin users directly.
import sys, numpy as np
D = sys.argv[1]; V = np.load(f"{D}/sphfit_c1737936000_k24_r172.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets, eu = T["e_ts"], T["e_user"]
NE = len(ets); ehas = np.bincount(rev, weights=rc, minlength=NE) > 0
# per-event sums: clicked vector, skipped vectors on clicked slates, skipped vectors on no-click slates
Ec = np.zeros((NE, 8)); np.add.at(Ec, rev[rc], V[ri[rc]])
Es = np.zeros((NE, 8)); np.add.at(Es, rev[~rc], V[ri[~rc]])
# events per user in time order
o = np.lexsort((ets, eu)); eu_o, ev_o = eu[o], o
starts = np.r_[0, np.flatnonzero(np.diff(eu_o)) + 1]; ends = np.r_[starts[1:], len(eu_o)]
lams = [0.0, 0.02, 0.04, 0.06, 0.1, 0.15, 0.25, 0.4]
for k in (1, 2, 3):
    C, Ssame, Snc, Y, nnc = [], [], [], [], []
    for s, e in zip(starts, ends):
        evs = ev_o[s:e]; h = ehas[evs]; ck = np.flatnonzero(h)
        if len(ck) < k + 3: continue
        cut = ck[k - 1] + 1                       # events up to and including the k-th clicked event
        pre, fut = evs[:cut], evs[cut:]
        C.append(Ec[pre].sum(0)); Ssame.append(Es[pre][ehas[pre]].sum(0)); Snc.append(Es[pre][~ehas[pre]].sum(0)); nnc.append((~ehas[pre]).sum())
        Y.append(Ec[fut].sum(0))
    C, Ssame, Snc, Y, nnc = map(np.array, (C, Ssame, Snc, Y, nnc))
    def cos(a): return (np.einsum("ij,ij->i", a, Y) / (np.linalg.norm(a, axis=1) * np.linalg.norm(Y, axis=1) + 1e-12)).mean()
    print(f"\nk={k} clicked events: {len(C):,} users, mean no-click slates before the k-th click {nnc.mean():.1f}")
    print("  lam on SAME-slate skips  (no-click slates excluded): " + "  ".join(f"{l:.2f}:{cos(C - l * Ssame):.4f}" for l in lams))
    print("  lam on NO-CLICK-slate skips (same-slate lam=0.04):  " + "  ".join(f"{l:.2f}:{cos(C - 0.04 * Ssame - l * Snc):.4f}" for l in lams))
    print("  lam on BOTH equally:                                " + "  ".join(f"{l:.2f}:{cos(C - l * (Ssame + Snc)):.4f}" for l in lams))
    # value of skips in 'click equivalents': how many clicks does the best skip-aware k-click direction match?
