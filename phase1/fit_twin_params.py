import numpy as np
from scipy.optimize import minimize
src = open("twin.py", encoding="utf-8").read()
src = src.split("# ---- warm-up")[0]                       # reuse only the truth construction
import sys; sys.argv = ["twin.py", "1", "0", "0", "0", "data_twin_tmp"]
exec(src)
o = np.argsort(T["r_ev"], kind="stable"); C = T["r_item"][o].reshape(-1, 10); Y = T["r_click"][o].reshape(-1, 10)
ev = np.where(T["e_ts"] >= T0 + 4 * DAY)[0][:60000]
off = T["h_off"]
R = np.array([[x in set(T["h_item"][off[e]:off[e + 1]].tolist()) for x in C[e]] for e in ev], F32)
S = np.einsum("ed,ekd->ek", U[T["e_user"][ev]], V[C[ev]]); Ye = Y[ev]; has = Ye.max(1) == 1
def nll(th):
    b, g, c = th; zz = b * S + g * R; mx = np.maximum(zz.max(1), c)
    lse = mx + np.log(np.exp(zz - mx[:, None]).sum(1) + np.exp(c - mx))
    return float((lse - np.where(has, (zz * Ye).sum(1), c)).mean())
r = minimize(nll, [4.0, 0.5, 2.0], method="Nelder-Mead", options=dict(maxiter=500))
print("plug-in MLE (unit user vectors): beta %.3f  gamma %.3f  c0 %.3f  nll %.4f" % (*r.x, r.fun))
