#!/usr/bin/env python3
"""Fast taste-feature experiments: within-event AUC of history-vs-candidate cosine on the
day-6 validation events (VAL_DAY=4: the eval-like split), for different SVD weightings, ranks and recency decays."""
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

sys.argv = sys.argv[:1]
import pipeline as P  # noqa: E402

c = P.T0 + int(os.environ.get("VAL_DAY", 6)) * P.DAY
evs = np.sort(P.first_events(c, P.T0 + 7 * P.DAY))
T = P.T
sel = np.zeros(len(T["e_ts"]), bool); sel[evs] = True
rows = np.where(sel[T["r_ev"]])[0]
rows = rows[np.argsort(T["r_ev"][rows], kind="stable")]
ev_local = np.searchsorted(evs, T["r_ev"][rows])
it = T["r_item"][rows]
Y = T["r_click"][rows].reshape(-1, 10)
has = Y.max(1) == 1
H, HT, hlen = P.padded_hist(T, evs)
te = T["e_ts"][evs]

k = np.searchsorted(P.L_ts, c)
lu, li, lt = P.L_u[:k], P.L_i[:k], P.L_ts[:k]


def within_auc(score):
    S = score.reshape(-1, 10)[has]
    Yc = Y[has]
    s_click = S[Yc == 1][:, None]
    return float(((S < s_click).sum(1) + 0.5 * ((S == s_click).sum(1) - 1)).mean() / 9)


def embed(K, row_e, col_e, val="log", time_half=None):
    w = np.ones(len(lu))
    if time_half:
        w = 0.5 ** ((c - lt) / (time_half * P.DAY))
    X = sp.csr_matrix((w, (lu, li)), shape=(P.NU, P.NI))
    X.sum_duplicates()
    if val == "log":
        X.data = np.log1p(X.data) + (X.data > 0)
    elif val == "bin":
        X.data = np.minimum(X.data, 1.0)
    rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1e-9), row_e)) @ X
    cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1e-9), col_e))
    U, s, Vt = svds(X.astype(np.float64), k=K, random_state=0)
    V = (Vt.T * np.sqrt(s)).astype(np.float32)
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


def hq_cos(Vn, decay, mode="rank"):
    if mode == "rank":
        w = decay ** np.arange(P.HL)[::-1][None, :].repeat(len(evs), 0)
    else:  # decay per day of age
        w = decay ** ((te[:, None] - HT) / P.DAY)
    w = np.where(H >= 0, w, 0)
    q = np.einsum("ek,ekd->ed", w, Vn[np.maximum(H, 0)])
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
    return np.einsum("rd,rd->r", q[ev_local], Vn[it])


if __name__ == "__main__":
    base = embed(12, 0.5, 0.25)
    print("baseline K12 r0.5 c0.25, decay 0.85:", round(within_auc(hq_cos(base, 0.85)), 4), flush=True)
    for d in (0.6, 0.75, 0.9, 0.95, 1.0):
        print(f"  rank-decay {d}: {within_auc(hq_cos(base, d)):.4f}", flush=True)
    for d in (0.3, 0.5, 0.8):
        print(f"  per-day decay {d}: {within_auc(hq_cos(base, d, 'time')):.4f}", flush=True)
    for K, r, cc, v, th in [(12, 0.5, 0.0, "log", None), (12, 0.5, 0.5, "log", None), (12, 0.0, 0.25, "log", None),
                            (12, 1.0, 0.25, "log", None), (12, 0.5, 0.25, "bin", None), (12, 0.5, 0.25, "raw", None),
                            (12, 0.5, 0.25, "log", 3), (12, 0.5, 0.25, "log", 7), (10, 0.5, 0.25, "log", None),
                            (14, 0.5, 0.25, "log", None), (16, 0.5, 0.25, "log", None)]:
        Vn = embed(K, r, cc, v, th)
        print(f"K{K} row{r} col{cc} {v} half-life {th}: {within_auc(hq_cos(Vn, 0.85)):.4f}", flush=True)
