import numpy as np
import sph_user_exp as U
X, P, T, c, F32 = U.X, U.P, U.T, U.c, U.F32
Vs, ue, it = U.Vs, U.ue, U.it
lu, li = X.lu, X.li
Qsum = np.zeros((P.NU, 8), F32); np.add.at(Qsum, lu, Vs[li]); n = np.bincount(lu, minlength=P.NU).astype(F32)
uik = lu.astype(np.int64) * P.NI + li; kk, kc = np.unique(uik, return_counts=True)
row_u = ue[X.ev_local].astype(np.int64)
q = row_u * P.NI + it; pos = np.clip(np.searchsorted(kk, q), 0, len(kk) - 1); cnt = np.where(kk[pos] == q, kc[pos], 0).astype(F32)
# leave-one-out taste: remove this item's own clicks from the user's click mean
Qloo = (Qsum[row_u] - cnt[:, None] * Vs[it]) / np.maximum(n[row_u] - cnt, 1)[:, None]
s = np.einsum("rd,rd->r", Qloo / (np.linalg.norm(Qloo, axis=1, keepdims=True) + 1e-9), Vs[it])
y = X.Y.ravel(); rep = cnt > 0
print("--- satiation test (leave-one-out taste) ---")
print(f"repeat rows {rep.mean()*100:.2f}%  CTR repeat {y[rep].mean():.3f}  new {y[~rep].mean():.4f}")
qs = np.quantile(s[rep], [0, .25, .5, .75, 1])
for a, b in zip(qs[:-1], qs[1:]):
    m = (s >= a) & (s < b)
    print(f"  LOO cos in [{a:+.2f},{b:+.2f}): repeat CTR {y[m & rep].mean():.3f} (n={int((m & rep).sum())})  new CTR {y[m & ~rep].mean():.3f} (n={int((m & ~rep).sum())})")
for k in (1, 2, 3):
    m = cnt == k if k < 3 else cnt >= 3
    print(f"  clicked {k}{'+' if k == 3 else ''}x before: CTR {y[m].mean():.3f}  mean LOO cos {s[m].mean():+.3f}")
