# Round 5 diagnostic: errors-in-variables weighting of history items in the user taste estimate.
# Baseline = sph_user_exp's Rocchio (Qa - 0.8*(ns/(ns+50))*Qb). Variant: each clicked/skipped item's vector
# is weighted by a reliability r_i = n_i/(n_i+k) (n_i = item's fit-period clicks) before averaging.
import sys, os, time
sys.path.insert(0, os.getcwd())
import numpy as np
t0 = time.time()
import sph_user_exp as U
X, P, S, F32 = U.X, U.P, U.S, U.F32
Vs, ue, it = U.Vs, U.ue, U.it
icl = np.bincount(X.li, minlength=P.NI).astype(np.float64)
print("--- r5 errors-in-variables ---", flush=True)
def build(wi):
    Qa = np.zeros((P.NU, 8), np.float64); np.add.at(Qa, X.lu, Vs[X.li] * wi[X.li, None])
    na = np.zeros(P.NU); np.add.at(na, X.lu, wi[X.li])
    Qb = np.zeros((P.NU, 8), np.float64); np.add.at(Qb, S.su, Vs[S.si] * wi[S.si, None])
    nb = np.zeros(P.NU); np.add.at(nb, S.su, wi[S.si])
    return Qa / np.maximum(na, 1e-9)[:, None], Qb / np.maximum(nb, 1e-9)[:, None]
def ev(Qa, Qb, name):
    q = (Qa - 0.8 * (S.ns / (S.ns + 50)) * Qb).astype(F32)
    s = np.einsum("rd,rd->r", q[ue][X.ev_local], Vs[it])
    print(f"{name:44s} within-AUC {X.within_auc(s):.5f}", flush=True)
ev(*build(np.ones(P.NI)), "baseline (unweighted)")
for k in (2, 5, 10, 20):
    ev(*build(icl / (icl + k)), f"reliability n/(n+{k})")
# sum-based (not mean) so a user with only unreliable items is shrunk toward 0 overall
for k in (5,):
    w = icl / (icl + k)
    Qa = np.zeros((P.NU, 8)); np.add.at(Qa, X.lu, Vs[X.li] * w[X.li, None]); Qa /= np.maximum(S.cntu, 1)
    Qb = np.zeros((P.NU, 8)); np.add.at(Qb, S.su, Vs[S.si] * w[S.si, None]); Qb /= np.maximum(S.ns, 1)
    ev(Qa, Qb, f"reliability n/(n+{k}), count-normalised")
print(f"done in {time.time()-t0:.0f}s", flush=True)
