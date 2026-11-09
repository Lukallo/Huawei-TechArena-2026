"""Issue #3, check 1 (+ check 3): items shown together.
(a) are items that share a slate closer in the sphere-8 vectors than random pairs (popularity-matched)?
(b) item vectors from slate co-occurrence (SVD of the normalised item x item co-shown matrix, and of user x shown-item),
    scored like the click taste (mean of the user's clicked items before c), alone and blended with the PSKIP posterior.
Slates: train rows before c, optionally + the validation events' own slates + the eval slates (all label-free).

  VAL_DAY=4 K_SVD=14 python slate_cooc_exp.py
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

import slate_common as S

F32, NU, NI, Vu, P, X = S.F32, S.NU, S.NI, S.Vu, S.P, S.X
rng = np.random.default_rng(0)


def slate_matrix(e, i):
    _, e = np.unique(e, return_inverse=True)
    M = sp.csr_matrix((np.ones(len(i), F32), (e, i)), shape=(e.max() + 1, NI)); M.data[:] = 1
    return M


def pair_cos(e, i):
    """Mean cosine over the 45 pairs of each 10-item slate: (|sum v|^2 - 10) / 90."""
    o = np.argsort(e, kind="stable"); Sv = Vu[i[o]].reshape(-1, 10, S.D).sum(1)
    return ((Sv ** 2).sum(1) - 10) / 90


u_all, i_all, e_all = S.shown("train", "own", "eval")
pc = pair_cos(e_all, i_all)
null = pair_cos(e_all, rng.permutation(i_all))   # same items, same popularity, random slate membership
print(f"(a) {len(pc):,} slates (train before c + val + eval)")
print(f"    mean within-slate pair cosine {pc.mean():+.4f} vs permuted slates {null.mean():+.4f} "
      f"(diff {pc.mean() - null.mean():+.4f}, se {np.sqrt(pc.var() / len(pc) + null.var() / len(null)):.4f})")
# is the excess just 'the same user gets taste-near slates'? pairs across two slates of the same user
o = np.lexsort((e_all, u_all)); uo, eo, io = u_all[o], e_all[o], i_all[o]
first = np.r_[True, eo[1:] != eo[:-1]]
su = uo[first]; sv = Vu[io].reshape(-1, 10, S.D).mean(1)
same = su[1:] == su[:-1]
x_user = np.einsum("ij,ij->i", sv[1:][same], sv[:-1][same])
x_rand = np.einsum("ij,ij->i", sv[1:][same], sv[rng.integers(0, len(sv), same.sum())])
print(f"    slate-mean dot, two slates of the same user {x_user.mean():+.4f} vs random slate {x_rand.mean():+.4f} "
      f"(diff se {np.sqrt(x_user.var() / len(x_user) + x_rand.var() / len(x_rand)):.5f}, {len(x_user):,} pairs)")
print(f"    (for scale: one random unit pair has cos 0 +- {1 / np.sqrt(S.D):.3f}; a slate of 10 random items has "
      f"mean-vector dot ~0 +- {1 / (10 * np.sqrt(S.D)):.4f})")


def taste_score(G):
    """cos(mean of the user's clicked-item vectors before c, candidate) in the space G (rows unit-normalised)."""
    Q = np.zeros((NU, G.shape[1]), F32); np.add.at(Q, X.lu, G[X.li])
    Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
    return np.einsum("ij,ij->i", Q[S.ru], G[S.it])


def unit(A):
    return (A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)).astype(F32)


p0 = S.pclick(S.Z0)
print(f"\n(b) baseline PSKIP posterior (postF): within {S.within_ev(S.Z0).mean():.4f}  global {S.roc_auc_score(S.y, p0):.4f}")
print(f"    sphere-8 click-taste cosine alone (same scoring as below): within {S.within_ev(taste_score(Vu)).mean():.4f}")
for parts in (["train"], ["train", "own", "eval"]):
    u, i, e = S.shown(*parts)
    Ms = slate_matrix(e, i)
    C = (Ms.T @ Ms).tocsr(); C.setdiag(0); C.eliminate_zeros()
    dg = np.asarray(C.sum(1)).ravel()
    Cn = sp.diags(1 / np.sqrt(np.maximum(dg, 1))) @ C @ sp.diags(1 / np.sqrt(np.maximum(dg, 1)))
    Us = sp.csr_matrix((np.ones(len(i), F32), (u, i)), shape=(NU, NI)); Us.sum_duplicates()
    Us.data = np.log1p(Us.data)
    rn = np.asarray(Us.sum(1)).ravel(); cn = np.asarray(Us.sum(0)).ravel()
    Usn = sp.diags(1 / np.power(np.maximum(rn, 1), 0.4)) @ Us @ sp.diags(1 / np.power(np.maximum(cn, 1), 0.35))
    print(f"--- slates = {'+'.join(parts)}: {Ms.shape[0]:,} slates, {(dg > 0).sum():,} items co-shown")
    for name, A in (("item x item co-shown", Cn), ("user x shown-item", Usn)):
        for k in (8, 16):
            _, s_, Vt = svds(A.astype(np.float64), k=k, random_state=0)
            G = unit(Vt.T * np.sqrt(s_))
            f = taste_score(G)
            # how much of the sphere-8 geometry the co-show vectors recover (linear fit, items shown >= 20 times)
            ok = np.bincount(i, minlength=NI) >= 20
            W = np.linalg.lstsq(G[ok], Vu[ok], rcond=None)[0]
            r2 = 1 - ((Vu[ok] - G[ok] @ W) ** 2).sum() / ((Vu[ok] - Vu[ok].mean(0)) ** 2).sum()
            print(f"  {name} SVD k={k}: alone within {S.within_ev(f).mean():.4f}; R^2 of sphere-8 from it {r2:.3f}", flush=True)
            for w in (-0.5, 0.2, 0.5, 1.0):
                Z = S.Z0 + w * f
                print(S.fmt(f"    postF + {w:+.1f} * co-show taste cos", S.compare(p0, S.pclick(Z), S.Z0, Z)), flush=True)
