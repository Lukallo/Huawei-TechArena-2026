# Does the direction information per click depend on the user's click RATE (no-click events seen)?  Under MNL with a per-user
# outside utility, a click by a rarely-clicking user is a 'harder' choice -> more informative. Measure cos(first-k direction, future
# clicks) vs number of no-click events before the k-th click; then test kappa_u scaling by click rate on the held-out day.
import sys, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import ive
D = sys.argv[1]; C5, C6 = 1737849600, 1737936000; d = 8
V = np.load(f"{D}/sphfit_c1737936000_k24_r172.npy").astype(np.float64); V5 = np.load(f"{D}/sphfit_c1737849600_k24_lw.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); E = np.load(f"{D}/data/eval.npz"); NU = int(np.load(f"{D}/data/meta.npz")["n_users"]); NI = len(V)
print(f"history ts range: train h_ts {T['h_ts'][T['h_ts']>0].min()} .. e_ts min {T['e_ts'].min()}; eval h_ts min {E['h_ts'][E['h_ts']>0].min()}  (history older than the log start? {T['h_ts'][T['h_ts']>0].min() < T['e_ts'].min()})")
ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets, eu = T["e_ts"], T["e_user"]
NE = len(ets); ehas = np.bincount(rev, weights=rc, minlength=NE) > 0
Ec = np.zeros((NE, 8)); np.add.at(Ec, rev[rc], V[ri[rc]])
o = np.lexsort((ets, eu)); eu_o, ev_o = eu[o], o
starts = np.r_[0, np.flatnonzero(np.diff(eu_o)) + 1]; ends = np.r_[starts[1:], len(eu_o)]
for k in (1, 2, 3):
    C, Y, nnc = [], [], []
    for s, e in zip(starts, ends):
        evs = ev_o[s:e]; h = ehas[evs]; ck = np.flatnonzero(h)
        if len(ck) < k + 3: continue
        cut = ck[k - 1] + 1; pre_, fut = evs[:cut], evs[cut:]
        C.append(Ec[pre_].sum(0)); Y.append(Ec[fut].sum(0)); nnc.append(cut - k)
    C, Y, nnc = map(np.array, (C, Y, nnc))
    cs = np.einsum("ij,ij->i", C, Y) / (np.linalg.norm(C, axis=1) * np.linalg.norm(Y, axis=1) + 1e-12)
    print(f"k={k}: n={len(cs):,}  cos(first-{k} direction, future) by #no-click events before the k-th click: " + "  ".join(f"{lo}-{hi}:{cs[(nnc>=lo)&(nnc<=hi)].mean():.3f}(n={((nnc>=lo)&(nnc<=hi)).sum()})" for lo, hi in ((0,0),(1,1),(2,3),(4,7),(8,10**9))) + f"   corr {np.corrcoef(nnc, cs)[0,1]:+.3f}")
# held-out test: scale user concentration by a function of the user's pre-C5 click rate
rt = ets[rev]; pre = rt < C5; post = (rt >= C5) & (rt < C6)
n_pre = np.bincount(ri[pre & rc], minlength=NI).astype(float); m_pre = np.bincount(ri[pre], minlength=NI).astype(float)
nu_c = np.bincount(ru[pre & rc], minlength=NU).astype(float); nu_e = np.bincount(eu[ets < C5], minlength=NU).astype(float)
rate = (nu_c + 1) / (nu_e + 2)
pu, pi, py = ru[post], ri[post], rc[post]
def log_cd(k): k = np.maximum(k, 1e-6); return (d/2 - 1) * np.log(k) - (d/2) * np.log(2*np.pi) - (np.log(ive(d/2 - 1, k)) + k)
def A(k): k = np.maximum(k, 1e-6); return ive(d/2, k) / ive(d/2 - 1, k)
beta, w = 4.6, 0.03; Ai = A(2 * n_pre + 0.1 * m_pre)
Q = np.zeros((NU, 8)); np.add.at(Q, ru[pre & rc], V5[ri[pre & rc]]); Qs = np.zeros((NU, 8)); np.add.at(Qs, ru[pre & ~rc], V5[ri[pre & ~rc]])
sl = {"ALL": np.ones(len(pu), bool), "users<=2 clk": nu_c[pu] <= 2, "users 3-9": (nu_c[pu] >= 3) & (nu_c[pu] <= 9), "users>=10": nu_c[pu] >= 10}
for name, g in (("shipped (no rate scaling)", np.ones(NU)), ("x (1-rate)/(1-mean rate)", (1 - rate) / (1 - rate.mean())), ("x ((1-rate)/(1-mean))^0.5", ((1 - rate) / (1 - rate.mean())) ** 0.5), ("x rate/mean rate (opposite sign)", rate / rate.mean()), ("x (mean rate/rate)^0.5", (rate.mean() / rate) ** 0.5)):
    M = beta * g[:, None] * (Q - w * Qs); kap = np.linalg.norm(M, axis=1); Vi = V5 * Ai[:, None]
    dot = np.einsum("ij,ij->i", M[pu], Vi[pi]); nb = np.linalg.norm(Vi[pi], axis=1)
    s = log_cd(kap[pu]) - log_cd(np.sqrt(np.maximum(kap[pu] ** 2 + (beta * nb) ** 2 + 2 * beta * dot, 1e-12)))
    print(f"  kappa_u {name:34s} " + "  ".join(f"{k}:{roc_auc_score(py[v], s[v]):.4f}" for k, v in sl.items()))
