"""magpie discoverer diag 2: closed-form signed ALS on OBSERVED entries only (clicks +1, skips -A), no implicit zeros.
Differs from rglgb's WALS (every unobserved cell is a confidence-weighted zero) and from the team's SVD -> MNL fine-tune
-> 8-sphere. Pre-cutoff data only (VAL_DAY=4 cutoff 1737676800); scores every pool row by p_u.q_i; prints standalone
AUC, within-event AUC, within-event Spearman vs the r6_rg blend and vs rglgb. RAM < 1.5 GB (chunked normal equations).
  env: K (rank, 32), A (skip target magnitude, 0.3), LAM (ridge, 2.0), WS (skip weight, 1.0), SW (sweeps, 8)
"""
import os, time
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = "data"; CUT = 1737676800
K = int(os.environ.get("K", 32)); A = float(os.environ.get("A", 0.3)); LAM = float(os.environ.get("LAM", 2.0))
WS = float(os.environ.get("WS", 1.0)); SW = int(os.environ.get("SW", 8))
OUT = os.environ.get("OUT", "C:/Users/luka/AppData/Local/Temp/claude/mg_d1"); os.makedirs(OUT, exist_ok=True)
t0 = time.time(); rng = np.random.default_rng(0)
z = np.load(f"{D}/train.npz"); P = np.load("C:/Users/luka/magpie_pool/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["h_off"], z["h_item"], z["h_ts"]
NU, NI = int(e_user.max()) + 1, 50000
y = P["y_va"].astype(np.int8); ri = P["va_rowidx"]
rk = lambda v: rankdata(v) / len(v)
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
blend = rk(sum(W0[n] * rk(P[f"va_{n}"]) for n in W0)); rg = P["va_rglgb"]
vu, vi = r_user[ri], r_item[ri]


def within_spearman(a, b):
    Ar = rankdata(a.reshape(-1, 10), axis=1); Br = rankdata(b.reshape(-1, 10), axis=1)
    Ar -= Ar.mean(1, keepdims=True); Br -= Br.mean(1, keepdims=True)
    den = np.sqrt((Ar * Ar).sum(1) * (Br * Br).sum(1)); ok = den > 0
    return float(((Ar * Br).sum(1)[ok] / den[ok]).mean())


def within_auc(s):
    S = s.reshape(-1, 10); Y = y.reshape(-1, 10); has = Y.sum(1) == 1
    S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
    return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)


def report(name, s):
    print(f"{name:34s} AUC {roc_auc_score(y, s):.5f} within-AUC {within_auc(s):.4f} | within Spearman vs blend "
          f"{within_spearman(s, blend):.4f} vs rglgb {within_spearman(s, rg):.4f}  [{time.time()-t0:.0f}s]", flush=True)


pre_ev = e_ts < CUT; pre_row = pre_ev[r_ev]
cu, ci, cc = r_user[pre_row], r_item[pre_row], r_click[pre_row]
ev_of_h = np.repeat(np.arange(len(e_user)), np.diff(h_off)); hu = e_user[ev_of_h]; hk = h_ts < CUT
pos_pairs = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
skip_pairs = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0])
skip_pairs = skip_pairs[~np.isin(skip_pairs, pos_pairs)]            # a skipped-then-clicked pair counts as a click
U = np.concatenate([pos_pairs // NI, skip_pairs // NI]).astype(np.int32); I = np.concatenate([pos_pairs % NI, skip_pairs % NI]).astype(np.int32)
T = np.concatenate([np.ones(len(pos_pairs)), -A * np.ones(len(skip_pairs))]).astype(np.float32)
W = np.concatenate([np.ones(len(pos_pairs)), WS * np.ones(len(skip_pairs))]).astype(np.float32)
print(f"obs {len(U)} (pos {len(pos_pairs)}, skip {len(skip_pairs)}); K {K} A {A} LAM {LAM} WS {WS}; {time.time()-t0:.0f}s", flush=True)


def solve_side(idx_side, idx_other, F_other, n_side):
    """ridge solve for every entity on one side: argmin sum_obs w (t - f.x)^2 + LAM |x|^2, chunked normal equations."""
    G = np.zeros((n_side, K, K), np.float32); b = np.zeros((n_side, K), np.float32)
    CH = 150_000
    for s in range(0, len(idx_side), CH):
        a, o = idx_side[s:s + CH], idx_other[s:s + CH]; f = F_other[o]; w = W[s:s + CH]; t = T[s:s + CH]
        np.add.at(G, a, (f[:, :, None] * (f * w[:, None])[:, None, :]))
        np.add.at(b, a, f * (w * t)[:, None])
    G[:, np.arange(K), np.arange(K)] += LAM
    return np.linalg.solve(G, b[:, :, None])[:, :, 0]


Q = rng.normal(0, 0.1, (NI, K)).astype(np.float32); Pm = np.zeros((NU, K), np.float32)
for sw in range(SW):
    Pm = solve_side(U, I, Q, NU)
    Q = solve_side(I, U, Pm, NI)
    if sw % 2 == 1 or sw == SW - 1:
        s = (Pm[vu] * Q[vi]).sum(1).astype(np.float64); report(f"signedALS sweep {sw}", s)
s = (Pm[vu] * Q[vi]).sum(1).astype(np.float64)
# cosine variant (sphere-like normalisation) and the item-norm-free variant
qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-6); pn = Pm / (np.linalg.norm(Pm, axis=1, keepdims=True) + 1e-6)
report("signedALS cos(p,q)", (pn[vu] * qn[vi]).sum(1).astype(np.float64))
report("signedALS p.q/|q|", (Pm[vu] * qn[vi]).sum(1).astype(np.float64))
tag = f"K{K}_A{A}_L{LAM}_W{WS}"
np.save(f"{OUT}/mg_d2_{tag}_va.npy", s); np.save(f"{OUT}/mg_d2_{tag}_Q.npy", Q); np.save(f"{OUT}/mg_d2_{tag}_P.npy", Pm)
print("saved", tag)
