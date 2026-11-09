import numpy as np
from softmax_ft import finetune
import base_sweep as BS
X, P, T, c = BS.X, BS.P, BS.T, BS.c
rng = np.random.default_rng(0)
import os; ALL = os.environ.get('ALL') == '1'
NI = P.NI
# each user's pool = distinct items shown to them in logged slates before c, with exposure counts
m = T["r_ts"] < c
pk, pc = np.unique(T["r_user"][m].astype(np.int64) * NI + T["r_item"][m], return_counts=True)
pu, pi = (pk // NI).astype(np.int32), (pk % NI).astype(np.int32)
start = np.searchsorted(pu, np.arange(P.NU)); end = np.searchsorted(pu, np.arange(P.NU), side="right")
# warm-up clicks only (never part of a logged slate), in time order per user, with their preceding clicks as query
o = np.lexsort((X.lt, X.lu)); u_s, i_s, t_s = X.lu[o], X.li[o], X.lt[o]
st = np.r_[0, np.flatnonzero(np.diff(u_s)) + 1]; pos = np.arange(len(u_s)) - np.repeat(st, np.diff(np.r_[st, len(u_s)]))
cand_idx = np.where((t_s < P.T0) & (pos >= int(os.environ.get('MINPOS', 3))))[0]
q = u_s[cand_idx].astype(np.int64) * NI + i_s[cand_idx]
inpool = np.isin(q, pk); cand_idx = cand_idx if ALL else cand_idx[inpool]
plen = end[u_s[cand_idx]] - start[u_s[cand_idx]]
cand_idx = cand_idx[plen >= 10]
print(f"warm-up clicks usable as pool pseudo-slates: {len(cand_idx):,}", flush=True)
K = 9
C = np.zeros((len(cand_idx), 10), np.int32); C[:, 0] = i_s[cand_idx]
for r, k in enumerate(cand_idx):                     # 9 alternatives drawn uniformly from the user's pool, excluding the click
    uu = u_s[k]; items = pi[start[uu]:end[uu]]
    alt = items[items != i_s[k]]
    C[r, 1:] = rng.choice(alt, K, replace=len(alt) < K)
H = np.full((len(cand_idx), 20), -1, np.int32)
for j in range(1, 21):
    ok = pos[cand_idx] >= j; H[ok, 20 - j] = i_s[cand_idx[ok] - j]
cpos = np.zeros(len(cand_idx), np.int64)
Vn = X.embed(14, 0.4, 0.35)
real = (BS.items_by_ev[BS.tr], BS.y_by_ev[BS.tr].argmax(1), BS.allH[BS.tr].astype(np.int32))
V, _ = finetune(Vn, *real, epochs=8, log=lambda *a: None)
print(f"real slates only:                    sphere-8 within-AUC {BS.sph_auc(V):.4f}", flush=True)
for frac in (1.0,):
    n = int(len(cand_idx) * frac)
    V, _ = finetune(Vn, np.concatenate([real[0], C[:n]]), np.concatenate([real[1], cpos[:n]]),
                    np.concatenate([real[2], H[:n]]), epochs=8, log=lambda *a: None)
    print(f"real + {n:,} pool pseudo-slates: sphere-8 within-AUC {BS.sph_auc(V):.4f}", flush=True)
