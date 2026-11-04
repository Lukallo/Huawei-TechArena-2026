"""Staleness / activity temperature columns: probit(rank(base)) * g(event feature), plus raw event features."""
import numpy as np
from scipy.stats import rankdata, norm
z = np.load("data/r8/pool_r6_rg.npz"); t = np.load("data/train.npz"); F = np.load("fe2/r2_feats.npz"); rev = t["r_ev"]
sets = {"va": (rev[z["va_rowidx"]], np.load("data/r8/box2_PROBE_P5_va.npy")),
        "d6": (rev[np.load("data/r8/d6/box5_d6_rows.npy")], np.load("data/r8/d6/lev2_d6base_v3.npy"))}
for n, (ev, b) in sets.items():
    k = np.searchsorted(F[f"{n}_evs"], ev); pb = norm.ppf((rankdata(b) - .5) / len(b))
    g = {"gap": F[f"{n}_gap"][k], "lev": np.nan_to_num(F[f"{n}_d_last_ev"][k], nan=7.), "lclk": np.nan_to_num(F[f"{n}_d_last_clk"][k], nan=7.),
         "lnp": np.log1p(F[f"{n}_nprior"][k]), "nh": F[f"{n}_nhist"][k].astype(float)}
    for gn, x in g.items():
        np.save(f"fe2/cols/raw_{gn}_{n}.npy", x.astype(np.float32))
        np.save(f"fe2/cols/pbx_{gn}_{n}.npy", (pb * np.log1p(x)).astype(np.float32))
