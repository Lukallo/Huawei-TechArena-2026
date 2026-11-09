#!/usr/bin/env python3
"""box6 R119: does the order of the 10 candidates encode the sampler? (Marsellus 23:43)

Per train event < C4: Spearman(slot index, item popularity rank < cut) and Spearman(slot index, u.v_i) with
u = Rocchio of clicks < C4 (rows + history), V = the dataset's joint-MAP b14.  Report the per-event distributions
on real and twin v3 (mean, sd, quantiles, fraction |rho|>0.2/0.3, bimodality coefficient).
"""
import numpy as np
from scipy.stats import kurtosis, rankdata, skew

C4, NI = 1737676800, 50000
SLOT = np.arange(10)


def spearman_slot(vals):
    r = rankdata(vals)
    if r.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(SLOT, r)[0, 1])


def load(data_dir, V):
    T = np.load(f"{data_dir}/train.npz")
    o = np.argsort(T["r_ev"], kind="stable")
    C = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10).astype(bool)
    eu, ets = T["e_user"].astype(np.int64), T["e_ts"]
    # Rocchio user: train clicks < C4 + history clicks < C4
    pre = ets < C4
    ru = np.repeat(eu[pre], 1)[:0]  # placeholder
    # row clicks
    cu = np.repeat(eu[pre], 10); ci = C[pre].ravel(); cy = Y[pre].ravel()
    cu, ci = cu[cy], ci[cy]
    hl = np.diff(T["h_off"]); hu = np.repeat(eu, hl); hi = T["h_item"].astype(np.int64); ht = T["h_ts"]
    hm = ht < C4
    U = np.zeros((54456, V.shape[1])); np.add.at(U, cu, V[ci]); np.add.at(U, hu[hm], V[hi[hm]])
    n = np.linalg.norm(U, axis=1); U = U / np.maximum(n, 1e-12)[:, None]
    # item popularity = click count < C4 (rows + history)
    pop = np.bincount(np.r_[ci, hi[hm]], minlength=NI).astype(np.float64)
    pv, tv = [], []
    for e in np.flatnonzero(pre):
        items = C[e]
        pv.append(spearman_slot(pop[items]))
        if n[eu[e]] < 1e-9:
            tv.append(0.0)
        else:
            tv.append(spearman_slot(U[eu[e]] @ V[items].T))
    return np.array(pv), np.array(tv), float((n[eu[pre]] < 1e-9).mean())


def report(name, x):
    bc = float((skew(x) ** 2 + 1) / (kurtosis(x, fisher=True) + 3))
    print(f"{name}: n {len(x):,} mean {x.mean():+.4f} sd {x.std():.4f} q01 {np.quantile(x,.01):+.3f} "
          f"q10 {np.quantile(x,.1):+.3f} q50 {np.quantile(x,.5):+.3f} q90 {np.quantile(x,.9):+.3f} "
          f"q99 {np.quantile(x,.99):+.3f} |rho|>.2 {np.mean(np.abs(x)>.2):.3f} |rho|>.3 {np.mean(np.abs(x)>.3):.3f} "
          f"BC {bc:.3f}")
    return bc


if __name__ == "__main__":
    Vr = np.load("../box6_dl/r111/wolfin_box3_joint_b14_c4_V.npy").astype(np.float64)
    Vr /= np.linalg.norm(Vr, axis=1, keepdims=True) + 1e-12
    z = np.load("box6_r111/twin3/joint_b14.npz"); Vt = z["V"].astype(np.float64)
    Vt /= np.linalg.norm(Vt, axis=1, keepdims=True) + 1e-12
    for name, d, V in (("real", "data", Vr), ("twin_v3", "box6_r111/twin3", Vt)):
        pv, tv, noU = load(d, V)
        print(f"== {name} (no Rocchio u {noU:.3f})")
        report(f"{name} pop_order", pv); report(f"{name} taste_order", tv)
    print("R119_DONE")
