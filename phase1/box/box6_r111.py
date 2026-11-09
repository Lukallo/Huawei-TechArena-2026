#!/usr/bin/env python3
"""box6 R111 H4 + H5 (Marsellus 23:28): empty-history outside constant and event persistence, real vs twin v3.

H4: MNL with beta fixed at 14, U/V at the dataset's joint-MAP b14, outside constant c_E for events with an empty
    own history and c_N otherwise; gamma (repeat) and c_E/c_N fitted by ML on events < C4.  Report c_E-c_N and the
    has-click rates.  (The same estimator on real and twin makes the comparison like-for-like.)
H5: consecutive event pairs < C4: y_{t+1} ~ 1 + y_t + a_{t+1} + y_t*a_{t+1}, where a = mean_i u.v_i over the event's
    10 shown items and u,v are the dataset's joint-MAP b14 vectors.  OLS, cluster-robust SE by user.  Real vs twin.
"""
import os

import numpy as np
from scipy.optimize import minimize

C4, NI = 1737676800, 50000
REAL = "data"
TWIN = "box6_r111/twin3"
REAL_U = "../box6_dl/r111/wolfin_box3_joint_b14_c4_U.npy"
REAL_V = "../box6_dl/r111/wolfin_box3_joint_b14_c4_V.npy"
TWIN_JOINT = f"{TWIN}/joint_b14.npz"


def load_uv(real=True):
    if real:
        U, V = np.load(REAL_U), np.load(REAL_V)
    else:
        z = np.load(TWIN_JOINT); U, V = z["U"], z["V"]
    U = U.astype(np.float64); V = V.astype(np.float64)
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    return U, V


def h4(name, data_dir, U, V):
    T = np.load(f"{data_dir}/train.npz")
    o = np.argsort(T["r_ev"], kind="stable")
    C = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10).astype(bool)
    eu, ets, hl = T["e_user"].astype(np.int64), T["e_ts"], np.diff(T["h_off"])
    pre = np.flatnonzero(ets < C4); Cp, Yp, Up = C[pre], Y[pre], eu[pre]; emp = hl[pre] == 0
    hu = np.repeat(T["e_user"].astype(np.int64), hl)
    key = np.unique(np.repeat(np.arange(len(ets)), hl).astype(np.int64) * NI + T["h_item"].astype(np.int64))
    R = np.isin(pre[:, None].astype(np.int64) * NI + Cp, key).astype(np.float64)
    F = np.einsum("nd,nkd->nk", U[Up], V[Cp])
    yo = (~Yp.any(1)).astype(np.float64)

    def nll(th):
        g, cE, cN = th
        z = 14.0 * F + g * R; z0 = np.where(emp, cE, cN); m = np.maximum(z.max(1), z0)
        return -((z * Yp).sum(1) + z0 * yo - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))).mean()

    def nll_shared(th):
        g, c = th
        z = 14.0 * F + g * R; z0 = np.full(len(z), c); m = np.maximum(z.max(1), z0)
        return -((z * Yp).sum(1) + z0 * yo - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))).mean()

    th = minimize(nll, [0.2, 4.0, 4.0], method="L-BFGS-B",
                  bounds=[(-5, 5), (-20, 20), (-20, 20)]).x
    th0 = minimize(nll_shared, [0.2, 4.0], method="L-BFGS-B", bounds=[(-5, 5), (-20, 20)]).x
    print(f"H4 {name}: events<C4 {len(pre):,}, empty {emp.mean():.4f} | has-click empty {(1-yo[emp]).mean():.4f} "
          f"non-empty {(1-yo[~emp]).mean():.4f} | gamma {th[0]:.3f} c_E {th[1]:.3f} c_N {th[2]:.3f} "
          f"c_E-c_N {th[1]-th[2]:+.3f} | NLL gain {nll_shared(th0)-nll(th):+.6f}/event", flush=True)
    return dict(name=name, n=int(len(pre)), emp=float(emp.mean()), hc_empty=float((1-yo[emp]).mean()),
                hc_non=float((1-yo[~emp]).mean()), gamma=float(th[0]), cE=float(th[1]), cN=float(th[2]),
                dc=float(th[1] - th[2]), nll_gain=float(nll_shared(th0) - nll(th)))


def h5(name, data_dir, U, V):
    T = np.load(f"{data_dir}/train.npz")
    o = np.argsort(T["r_ev"], kind="stable")
    C = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10).astype(bool)
    eu, ets = T["e_user"].astype(np.int64), T["e_ts"]
    pre = np.flatnonzero(ets < C4); C, Y, eu, ets = C[pre], Y[pre], eu[pre], ets[pre]
    y = Y.any(1).astype(np.float64)
    a = np.einsum("nd,nkd->nk", U[eu], V[C]).mean(1)
    a = (a - a.mean()) / (a.std() + 1e-12)
    order = np.lexsort((ets, eu)); eu, ets, y, a = eu[order], ets[order], y[order], a[order]
    same = eu[1:] == eu[:-1]
    has0, has1, a1, uu = y[:-1][same], y[1:][same], a[1:][same], eu[1:][same]
    X = np.column_stack([np.ones(len(has0)), has0, a1, has0 * a1])
    b = np.linalg.lstsq(X, has1, rcond=None)[0]
    res = has1 - X @ b
    XtX = np.linalg.inv(X.T @ X)
    meat = np.zeros((4, 4))
    # cluster-robust by user
    for g in np.unique(uu):
        m = uu == g
        if m.sum() == 0:
            continue
        s = X[m].T @ res[m]
        meat += np.outer(s, s)
    cov = XtX @ meat @ XtX
    se = np.sqrt(np.diag(cov))
    names = ["const", "has_t", "a_t1", "has_t:a_t1"]
    print(f"H5 {name}: pairs {len(has0):,}, users {len(np.unique(uu)):,} | mean has_t {has0.mean():.3f} "
          f"has_t+1 {has1.mean():.3f} | a mean 0 sd 1 | OLS (cluster SE):", flush=True)
    for n, bb, ss in zip(names, b, se):
        print(f"    {n:12s} {bb:+.4f}  se {ss:.4f}  t {bb/ss:+.2f}", flush=True)
    return dict(name=name, pairs=int(len(has0)), users=int(len(np.unique(uu))), has0=float(has0.mean()),
                has1=float(has1.mean()), **{f"b_{n}": float(v) for n, v in zip(names, b)},
                **{f"se_{n}": float(v) for n, v in zip(names, se)})


if __name__ == "__main__":
    Ur, Vr = load_uv(True); Ut, Vt = load_uv(False)
    print("U/V", Ur.shape, Vr.shape, Ut.shape, Vt.shape, flush=True)
    r4 = h4("real", REAL, Ur, Vr); t4 = h4("twin_v3", TWIN, Ut, Vt)
    r5 = h5("real", REAL, Ur, Vr); t5 = h5("twin_v3", TWIN, Ut, Vt)
    import pandas as pd
    pd.DataFrame([r4, t4]).to_csv("research_notes/2026-11-03_box6_r111_h4.tsv", sep="\t", index=False)
    pd.DataFrame([r5, t5]).to_csv("research_notes/2026-11-03_box6_r111_h5.tsv", sep="\t", index=False)
    print("R111_DONE", flush=True)
