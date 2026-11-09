import numpy as np
import sph_user_exp as U   # sphere vectors Vs (unit), Qa (click mean), Qb (skip mean), ev()
S, X, P, T, c, F32 = U.S, U.X, U.P, U.T, U.c, U.F32
Vs, Qa, Qb, ev = U.Vs, U.Qa, U.Qb, U.ev
m = T["r_ts"] < c
na = np.bincount(T["r_user"][m], minlength=P.NU)[:, None].astype(F32)
Qall = np.zeros_like(Qa); np.add.at(Qall, T["r_user"][m], Vs[T["r_item"][m]]); Qall /= np.maximum(na, 1)
print("--- slate-centroid tests in sphere space ---", flush=True)
ev(Qall, "shown-items centroid ALONE (no clicks)")
ev(Qa, "clicked-items mean alone")
for g in (-0.8, -0.4, 0.4, 0.8):
    ev(Qa + g * Qall, f"clicks + {g:+.1f} * shown centroid")
# low-activity users specifically
ucl = np.bincount(X.lu, minlength=P.NU)[U.ue]
few = ucl < np.percentile(ucl, 33)
def ev_sub(q, name):
    s = np.einsum("rd,rd->r", q[U.ue][X.ev_local], Vs[U.it]).reshape(-1, 10)
    Sx = s[X.has & few]; Yc = X.Y[X.has & few]; sc = Sx[Yc == 1][:, None]
    print(f"  low-activity users: {name:30s} {((sc > Sx) + 0.5 * (sc == Sx)).sum(1).mean() / 9 - 1/18:.4f}", flush=True)
ev_sub(Qa - 0.8 * (U.S.ns / (U.S.ns + 50)) * Qb, "current Rocchio")
ev_sub(Qall, "shown centroid alone")
