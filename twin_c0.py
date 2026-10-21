import numpy as np, sys
from scipy.optimize import brentq
src = open("twin.py", encoding="utf-8").read().split("# ---- warm-up")[0]
sys.argv = ["twin.py", "1", "0", "0", "0", "data_twin_tmp"]; exec(src)
o = np.argsort(T["r_ev"], kind="stable"); C = T["r_item"][o].reshape(-1, 10)
ev = rng.choice(len(T["e_ts"]), 100000, replace=False)
S = np.einsum("ed,ekd->ek", U[T["e_user"][ev]], V[C[ev]])
for b in (6.7, 10.0):
    lse = np.log(np.exp(b * S).sum(1))
    f = lambda c: np.mean(1 / (1 + np.exp(lse - c))) - 0.371
    print(f"beta {b}: c0 = {brentq(f, -10, 30):.3f}")
