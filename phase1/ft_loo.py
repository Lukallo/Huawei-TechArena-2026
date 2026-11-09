#!/usr/bin/env python3
"""Item-vector test: softmax fine-tune with the user's OTHER clicks as context (a set, including clicks after the
example but before the cutoff) and, optionally, the slate-less click-log clicks as extra examples.

Idea from ATU's public results log (their +0.008 and +0.010 public steps). Our get_ft() uses only the <=20 earlier
history items as context and only clicked slate events as examples. This script fits both versions from the same
SVD init on clicks before cutoff c and scores them on the eval-like split (each user's first event at/after c) by the
within-event AUC of q.V[j] + b[j], q = mean vector of all the user's clicks before c (no per-user parameters).

  VAL_DAY=4 K_SVD=14 LOGW=0.1 python ft_loo.py
  env: CTX=loo|hist (context for slate examples), LOGW (weight of click-log examples, 0 = none), EPOCHS, SEED, SAVE=1
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score

VAL_DAY = float(os.environ.get("VAL_DAY", 4))
sys.argv = sys.argv[:1]
import pipeline as P  # noqa: E402
from mf import Adam, _scatter  # noqa: E402

F32 = np.float32
CTX = os.environ.get("CTX", "loo")
LOGW = float(os.environ.get("LOGW", 0.1))
EPOCHS = int(os.environ.get("EPOCHS", 8))
SEED = int(os.environ.get("SEED", 0))
log = P.log
T, NU, NI = P.T, P.NU, P.NI
c = int(P.T0 + VAL_DAY * P.DAY)

# ---- SVD init, exactly as build_ft.py / pipeline.build
k = np.searchsorted(P.L_ts, c)
cu, ci = P.L_u[:k].astype(np.int64), P.L_i[:k].astype(np.int64)
lk, lc, _ = P.count_keys(cu * NI + ci)
X = sp.csr_matrix((np.ones(len(lk), F32) + np.log(lc), ((lk // NI), (lk % NI))), shape=(NU, NI))
rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), P.SVD_ROW)) @ X
cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), P.SVD_COL))
_, s_, Vt_ = svds(X.astype(np.float64), k=P.K_SVD, random_state=0)
Ve = (Vt_.T * np.sqrt(s_)).astype(F32)
Vn = Ve / (np.linalg.norm(Ve, axis=1, keepdims=True) + 1e-9)

# ---- user click sets before c (each logged click once)
A = sp.csr_matrix((np.ones(k, F32), (cu, ci)), shape=(NU, NI)); A.sum_duplicates()
nclk = np.asarray(A.sum(1)).ravel().astype(F32)
log(f"c=day{VAL_DAY:g}: {k:,} logged clicks before c, {(nclk > 0).sum():,} users")

# ---- slate examples: clicked events before c
o = np.argsort(T["r_ev"], kind="stable")
cand_all = T["r_item"][o].reshape(-1, 10); y_all = T["r_click"][o].reshape(-1, 10)
ev = np.where((T["e_ts"] < c) & (y_all.max(1) == 1))[0]
s_cand, s_pos, s_user = cand_all[ev], y_all[ev].argmax(1), T["e_user"][ev]
s_item = s_cand[np.arange(len(ev)), s_pos]
if CTX == "hist":
    H, _, _ = P.padded_hist(T, ev)
else:
    keep = nclk[s_user] >= 2
    s_cand, s_pos, s_user, s_item = s_cand[keep], s_pos[keep], s_user[keep], s_item[keep]
    H = None
log(f"slate examples: {len(s_pos):,} (context {CTX})")

# ---- click-log examples: logged clicks before c that are not slate clicks, 9 impression-sampled negatives
if LOGW > 0:
    m = T["r_click"] == 1
    skey = np.unique((T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]) * 100000 + (T["r_ts"][m] // 60) % 100000)
    lkey = (cu * NI + ci) * 100000 + (P.L_ts[:k] // 60) % 100000
    lm = ~np.isin(lkey, skey) & (nclk[cu] >= 2)
    l_user, l_item = cu[lm].astype(np.int32), ci[lm].astype(np.int32)
    imp = np.bincount(T["r_item"][T["r_ts"] < c], minlength=NI).astype(np.float64)
    imp_cdf = np.cumsum(imp) / imp.sum()
    log(f"click-log examples: {len(l_item):,} (weight {LOGW})")
else:
    l_user = l_item = np.zeros(0, np.int32)


def query(users, excl, Vs):
    """Mean vector of each user's clicks before c, leaving out one occurrence of item excl (or none if excl<0)."""
    Ar = A[users]
    S = np.asarray(Ar @ Vs, dtype=F32)
    n = nclk[users].copy()
    has = excl >= 0
    S[has] -= Vs[excl[has]]; n[has] -= 1
    return S / np.maximum(n, 1)[:, None], Ar, n


def train():
    rng = np.random.default_rng(SEED)
    V = (Vn * 3.0).astype(F32).copy(); b = np.zeros((NI, 1), F32)
    opt = Adam([V, b], 0.003)
    ns, nl = len(s_pos), len(l_item)
    for ep in range(EPOCHS):
        # one combined pass: slate examples and click-log examples shuffled together
        kind = np.concatenate([np.zeros(ns, np.int8), np.ones(nl, np.int8)])
        idx = np.concatenate([np.arange(ns), np.arange(nl)])
        perm = rng.permutation(len(idx)); kind, idx = kind[perm], idx[perm]
        tot = 0.0
        for s in range(0, len(idx), 20000):
            kk, ii = kind[s:s + 20000], idx[s:s + 20000]
            si, li = ii[kk == 0], ii[kk == 1]
            C = np.concatenate([s_cand[si], np.zeros((len(li), 10), np.int32)])
            pos = np.concatenate([s_pos[si], np.zeros(len(li), np.int64)])
            if len(li):
                C[len(si):, 0] = l_item[li]
                C[len(si):, 1:] = np.searchsorted(imp_cdf, rng.random((len(li), 9)))
            w = np.concatenate([np.ones(len(si), F32), np.full(len(li), LOGW, F32)])
            users = np.concatenate([s_user[si], l_user[li]])
            excl = np.concatenate([s_item[si], l_item[li]]).astype(np.int64)
            B = len(users)
            if CTX == "hist":  # baseline context for slate rows: the <=20 earlier history items
                q = np.zeros((B, V.shape[1]), F32); Ar = None
                h = H[si]; ok = h >= 0; cnt = np.maximum(ok.sum(1, keepdims=True), 1).astype(F32)
                q[:len(si)] = (V[np.maximum(h, 0)] * ok[:, :, None]).sum(1) / cnt
                ql, Arl, nl_ = query(users[len(si):], excl[len(si):], V)
                q[len(si):] = ql
            else:
                q, Ar, nn = query(users, excl, V)
            Vc = V[C]
            z = np.einsum("bd,bkd->bk", q, Vc) + b[C, 0]
            z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            tot -= (w * np.log(p[np.arange(B), pos] + 1e-9)).sum()
            g = p; g[np.arange(B), pos] -= 1; g *= (w / B)[:, None]
            gq = np.einsum("bk,bkd->bd", g, Vc)
            gV = _scatter(C.ravel(), (g[:, :, None] * q[:, None, :]).reshape(-1, V.shape[1]), NI)
            if CTX == "hist":
                gqs = (gq[:len(si)] / cnt)[:, None, :] * ok[:, :, None]
                gV += _scatter(np.maximum(h, 0).ravel(), gqs.reshape(-1, V.shape[1]), NI)
                if len(li):
                    gql = gq[len(si):] / np.maximum(nl_, 1)[:, None]
                    gV += np.asarray(Arl.T @ gql, dtype=F32)
                    gV -= _scatter(excl[len(si):], gql, NI)
            else:
                gqn = gq / np.maximum(nn, 1)[:, None]
                gV += np.asarray(Ar.T @ gqn, dtype=F32)
                gV -= _scatter(excl, gqn, NI)
            gV += (1e-4 / B) * V * (np.bincount(C.ravel(), minlength=NI)[:, None] > 0)
            gb = np.bincount(C.ravel(), weights=g.ravel(), minlength=NI).astype(F32)[:, None]
            opt.step([gV, gb])
        log(f"  epoch {ep + 1}/{EPOCHS}: loss {tot / (ns + LOGW * nl):.4f}   val {score(V, b)}")
    return V, b


# ---- eval-like split: each user's first event at/after c
ve = np.where(T["e_ts"] >= c)[0]
_, first = np.unique(T["e_user"][ve], return_index=True)
ve = ve[first]
v_cand, v_y, v_user = cand_all[ve], y_all[ve], T["e_user"][ve]
vq_ok = nclk[v_user] > 0


def score(V, b):
    q, _, _ = query(v_user, np.full(len(v_user), -1), V)
    z = np.einsum("bd,bkd->bk", q, V[v_cand]) + b[v_cand, 0]
    clk = (v_y.max(1) == 1) & vq_ok
    Z, Y = z[clk], v_y[clk]
    pz = (Z * Y).sum(1, keepdims=True)
    within = ((Z < pz).sum(1) + 0.5 * ((Z == pz).sum(1) - 1)).mean() / 9
    return f"within {within:.5f}  global {roc_auc_score(v_y[vq_ok].ravel(), z[vq_ok].ravel()):.5f}"


if __name__ == "__main__":
    log(f"validation: {len(ve):,} first events, {vq_ok.sum():,} with a click history")
    log(f"SVD init (no fine-tune):  {score(Vn * 3.0, np.zeros((NI, 1), F32))}")
    base = f"{P.DATA}/ft_c{c}_k{P.K_SVD}_r{P.SVD_ROW}_c{P.SVD_COL}_e{P.FT_EPOCHS}.npz"
    if os.path.exists(base):
        z = np.load(base); log(f"current get_ft vectors:   {score(z['V'], z['b'])}")
    V, b = train()
    log(f"FINAL ctx={CTX} logw={LOGW}: {score(V, b)}")
    if os.environ.get("SAVE"):
        out = f"{P.DATA}/ftloo_c{c}_k{P.K_SVD}_{CTX}_w{LOGW}_s{SEED}.npz"
        np.savez(out, V=V, b=b); log(f"saved {out}")
