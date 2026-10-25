"""Issue #3, check 1 follow-up: is the co-show gain over postF taste, or a stand-in for 'the user clicked this item before'?
postF's repeat bonus only sees the event's last-20 history; the co-show query uses the full click log before c.

  VAL_DAY=4 K_SVD=14 python slate_cooc_diag.py
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

import slate_common as S

F32, NU, NI, X = S.F32, S.NU, S.NI, S.X

u, i, e = S.shown("train")
_, e = np.unique(e, return_inverse=True)
Ms = sp.csr_matrix((np.ones(len(i), F32), (e, i)), shape=(e.max() + 1, NI)); Ms.data[:] = 1
C = (Ms.T @ Ms).tocsr(); C.setdiag(0); C.eliminate_zeros()
dg = np.sqrt(np.maximum(np.asarray(C.sum(1)).ravel(), 1))
_, s_, Vt = svds((sp.diags(1 / dg) @ C @ sp.diags(1 / dg)).astype(np.float64), k=16, random_state=0)
G = Vt.T * np.sqrt(s_); G = (G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)).astype(F32)
Q = np.zeros((NU, 16), F32); np.add.at(Q, X.lu, G[X.li]); Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
f = np.einsum("ij,ij->i", Q[S.ru], G[S.it])

# candidate already in the user's full click log before c (incl. warm-up), and how often
keys = np.unique(X.lu.astype(np.int64) * NI + X.li, return_counts=True)
q = S.ru.astype(np.int64) * NI + S.it
pos = np.clip(np.searchsorted(keys[0], q), 0, len(keys[0]) - 1)
prev = np.where(keys[0][pos] == q, keys[1][pos], 0).astype(np.float64)
print(f"candidates previously clicked by the user: {(prev > 0).mean():.4f} of rows, "
      f"{(prev[S.y == 1] > 0).mean():.4f} of clicked rows; already flagged by postF's last-20 repeat: {S.rep.mean():.4f}")
print(f"mean co-show cos: previously clicked {f[prev > 0].mean():.4f} vs not {f[prev == 0].mean():.4f}")

p0 = S.pclick(S.Z0)
print(S.fmt("postF + 1.0 * co-show cos", S.compare(p0, S.pclick(S.Z0 + f), S.Z0, S.Z0 + f)), flush=True)
best = None
for g in (0.3, 0.6, 1.0):
    Zr = S.Z0 + g * np.log1p(prev)
    r = S.compare(p0, S.pclick(Zr), S.Z0, Zr); print(S.fmt(f"postF + {g} * log1p(full-log clicks)", r), flush=True)
    best = (r["d_within"], g, Zr) if best is None or r["d_within"] > best[0] else best
_, g, Zr = best
pr = S.pclick(Zr)
for w in (0.5, 1.0):
    print(S.fmt(f"[repeat {g}] + {w} * co-show cos (vs repeat-only)", S.compare(pr, S.pclick(Zr + w * f), Zr, Zr + w * f)), flush=True)
# on events where no candidate was ever clicked by the user, the repeat channel is absent
ev_new = (prev.reshape(-1, 10) == 0).all(1)
for nm, sc in (("postF", S.Z0), ("postF + 1.0 * co-show", S.Z0 + f)):
    w_ = S.within_ev(sc); print(f"  events with no previously clicked candidate ({ev_new[S.has].mean():.3f} of clicked): "
                                f"{nm} within {w_[ev_new[S.has]].mean():.4f}")
