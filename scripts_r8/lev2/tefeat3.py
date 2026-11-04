# tefeat (TE / ID-cross view) + sphfit taste cosines for 3 item-vector sets fitted at the frame's own cut (data < cut).
import numpy as np
from tefeat import feats as feats0, NU, NI
R = "C:/Users/Adarsh Arun/Downloads/Huawei-TechArena-2026/data/"
KS = ("k20_prod", "k24_lw", "k28_prod")
def feats(T, src, rows, cut, g):
    X, names = feats0(T, src, rows, cut, g)
    e = src["r_ev"][rows]; i = src["r_item"][rows]; ho = src["h_off"]; hi_all = src["h_item"]; ht_all = src["h_ts"]
    ue, einv = np.unique(e, return_inverse=True); lens = ho[ue + 1] - ho[ue]
    hidx = np.concatenate([np.arange(ho[x], ho[x + 1]) for x in ue]); hev = np.repeat(np.arange(len(ue)), lens)
    hit = hi_all[hidx]; age = (src["e_ts"][ue][hev] - ht_all[hidx]) / 86400.
    F = {}; cnt = np.bincount(einv)
    for k in KS:
        V = np.load(R + f"sphfit_c{cut}_{k}.npy").astype(float); Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
        for nm, w in (("all", np.ones(len(hit))), ("rec", np.exp(-age / 2.0))):
            Q = np.zeros((len(ue), V.shape[1])); np.add.at(Q, hev, Vn[hit] * w[:, None])
            Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9); c = (Qn[einv] * Vn[i]).sum(1)
            F[f"sph_{k}_{nm}"] = c; F[f"sphW_{k}_{nm}"] = c - (np.bincount(einv, weights=c) / cnt)[einv]
            mx = np.full(len(ue), -9.); np.maximum.at(mx, einv, c); F[f"sphmax_{k}_{nm}"] = mx[einv]
        F[f"vnorm_{k}"] = np.linalg.norm(V, axis=1)[i]
    X2 = np.column_stack([X] + [np.asarray(F[k], np.float32) for k in F]); return X2, names + list(F)
