#!/usr/bin/env python3
"""Item-vector diversity test (issue #23; idea from other teams' public notes, docs/PROBE_TRANSFORMER.md section 18).

Every single estimator of the item vectors we tried saturates at the same level, and item-vector error dominates the
remaining gap. Independent estimators make partly independent errors, so averaging or stacking them can cut noise
in a way no single-estimator test shows. Built only from data before the VAL_DAY=4 cutoff, three families:

  cons   consensus sphere: the fine-tuned 8-sphere refit from several SVD sizes (K_SVD 12/14/16) and fine-tune seeds,
         each rotated onto the pipeline's own day-4 sphere by orthogonal Procrustes, averaged and renormalised; plus
         per-item disagreement across fits. User = Rocchio on the consensus vectors.
  als    implicit ALS (Hu, Koren & Volinsky 2008; confidence 1 + 10 x, reg 0.1, d = 16) on all clicks before the
         cutoff including warm-up; user factor . item factor and cosine.
  spec   spectral co-click embedding: top-16 SVD of the degree-normalised binary click matrix D_u^-1/2 X D_i^-1/2;
         user = mean of clicked items' unit vectors.

Each family gives a score per validation row plus its within-event rank and gap to the event max. Increment test as
exposure_test.py (b): LightGBM residual boosting from init_score = logit(p_lgb) on the 141 pipeline features with
and without the family, 2-fold by user, paired bootstrap over users.

  python diversity_test.py build    # writes data/div_feats.npz (slow part: the sphere refits)
  python diversity_test.py test
"""
import os
import sys
import time

import numpy as np

DAY, T0 = 86400, 1737331200
c = T0 + 4 * DAY
F32 = np.float32
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def sphere(Vf):
    Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:8]
    return unit(Vc @ W.T).astype(F32)


def build():
    os.environ.setdefault("K_SVD", "14")
    import scipy.sparse as sp
    from scipy.sparse.linalg import svds
    sys.argv = sys.argv[:1]                                                      # pipeline reads argv on import
    import pipeline as P
    from softmax_ft import finetune
    NU, NI, T = P.NU, P.NI, P.T
    k = np.searchsorted(P.L_ts, c); lu, li = P.L_u[:k].astype(np.int64), P.L_i[:k].astype(np.int64)  # clicks < c
    R = np.load("data/ovn_Rva.npy"); ru, ri = T["r_user"][R].astype(np.int64), T["r_item"][R].astype(np.int64)
    m = (T["e_ts"][T["r_ev"]] < c) & (T["r_click"] == 0); su, si = T["r_user"][m], T["r_item"][m]
    nc = np.bincount(lu, minlength=NU)[:, None]; ns = np.bincount(su, minlength=NU)[:, None]

    def rocchio(V):
        Qa = np.zeros((NU, V.shape[1]), F32); np.add.at(Qa, lu, V[li]); Qa /= np.maximum(nc, 1)
        Qb = np.zeros((NU, V.shape[1]), F32); np.add.at(Qb, su, V[si]); Qb /= np.maximum(ns, 1)
        return unit(Qa - 0.8 * (ns / (ns + 50)) * Qb)

    out = {}
    # ---------------------------------------------------------------- consensus sphere
    ref = sphere(np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"])
    o = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)
    items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
    tr = np.where((T["e_ts"] < c) & (y_by_ev.max(1) == 1))[0]
    H, _, _ = P.padded_hist(T, tr)
    lk, lc, _ = P.count_keys(lu * NI + li)
    fits = [ref]
    for ks, seed in ((12, 1), (14, 2), (16, 3), (12, 4), (16, 5)):
        X = sp.csr_matrix((np.ones(len(lk), F32) + np.log(lc), (lk // NI, lk % NI)), shape=(NU, NI))
        rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), 0.4)) @ X
        cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), 0.35))
        _, s_, Vt_ = svds(X.astype(np.float64), k=ks, random_state=seed)
        Ve = (Vt_.T * np.sqrt(s_)).astype(F32)
        V, _ = finetune(unit(Ve), items_by_ev[tr], y_by_ev[tr].argmax(1), H, epochs=8, seed=seed, log=lambda *a: None)
        Vs = sphere(V); Uo, _, Wo = np.linalg.svd(Vs.T @ ref); Vs = Vs @ (Uo @ Wo)        # Procrustes onto ref
        fits.append(Vs)
        log(f"  sphere refit K_SVD={ks} seed={seed}: median cosine to the pipeline's sphere "
            f"{np.median(np.einsum('ij,ij->i', Vs, ref)):.3f}")
    M = np.mean(fits, 0); disp = 1 - np.linalg.norm(M, axis=1); Vcons = unit(M)
    Ucons, Uref = rocchio(Vcons), rocchio(ref)
    out["cons_cos"] = np.einsum("ij,ij->i", Ucons[ru], Vcons[ri])
    out["cons_delta"] = out["cons_cos"] - np.einsum("ij,ij->i", Uref[ru], ref[ri])
    out["cons_disp"] = disp[ri]
    out["cons_fitstd"] = np.std([np.einsum("ij,ij->i", rocchio(V)[ru], V[ri]) for V in fits], 0)
    log("consensus built")
    # ---------------------------------------------------------------- implicit ALS
    lk2, lc2, _ = P.count_keys(lu * NI + li); xu, xi = lk2 // NI, lk2 % NI; conf = 10.0 * lc2.astype(F32)
    d, lam = 16, 0.1; rng = np.random.default_rng(0)
    Ua = (rng.standard_normal((NU, d)) * 0.01).astype(F32); Va = (rng.standard_normal((NI, d)) * 0.01).astype(F32)

    def solve(A_ids, B_ids, Bm, n):
        G = Bm.T @ Bm + lam * np.eye(d, dtype=F32); out_ = np.zeros((n, d), F32)
        order = np.argsort(A_ids, kind="stable"); a, b, w = A_ids[order], B_ids[order], conf[order]
        st = np.searchsorted(a, np.arange(n + 1))
        for lo in range(0, n, 4000):
            hi = min(n, lo + 4000); s0, s1 = st[lo], st[hi]
            aa, bb, ww = a[s0:s1] - lo, b[s0:s1], w[s0:s1]
            Yb = Bm[bb]
            A = np.repeat(G[None], hi - lo, 0)
            np.add.at(A, aa, ww[:, None, None] * Yb[:, :, None] * Yb[:, None, :])
            rhs = np.zeros((hi - lo, d), F32); np.add.at(rhs, aa, (1 + ww)[:, None] * Yb)
            out_[lo:hi] = np.linalg.solve(A, rhs[..., None])[..., 0]
        return out_
    for it in range(8):
        Ua = solve(xu, xi, Va, NU); Va = solve(xi, xu, Ua, NI)
    out["als_dot"] = np.einsum("ij,ij->i", Ua[ru], Va[ri])
    out["als_cos"] = np.einsum("ij,ij->i", unit(Ua)[ru], unit(Va)[ri])
    log("ALS built")
    # ---------------------------------------------------------------- spectral co-click
    Xb = sp.csr_matrix((np.ones(len(xu), np.float64), (xu, xi)), shape=(NU, NI))
    du = np.asarray(Xb.sum(1)).ravel(); di = np.asarray(Xb.sum(0)).ravel()
    Xn = sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ Xb @ sp.diags(1 / np.sqrt(np.maximum(di, 1)))
    _, s_, Vt_ = svds(Xn, k=17, random_state=0)
    o_ = np.argsort(-s_); Vsp = unit((Vt_[o_].T)[:, 1:17].astype(F32))         # drop the trivial top component
    Qs = np.zeros((NU, 16), F32); np.add.at(Qs, lu, Vsp[li]); Qs = unit(Qs)
    out["spec_cos"] = np.einsum("ij,ij->i", Qs[ru], Vsp[ri])
    log("spectral built")
    for k_ in [k for k in list(out) if k.endswith("_cos") or k == "als_dot"]:
        S = out[k_].reshape(-1, 10)
        out[k_ + "_rk"] = np.argsort(np.argsort(-S, 1), 1).ravel().astype(F32)
        out[k_ + "_dmax"] = (S - S.max(1, keepdims=True)).ravel()
    np.savez("data/div_feats.npz", **{k: v.astype(F32) for k, v in out.items()})
    log(f"wrote data/div_feats.npz: {sorted(out)}")


def test():
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from exposure_test import logit, wauc, within_ev
    rng = np.random.default_rng(0)
    F = dict(np.load("data/div_feats.npz"))
    X = np.load("data/ovn_Xva.npy").astype(F32); y = np.load("data/ovn_yva.npy").astype(np.float64)
    p = np.load("data/ovn_pva_lgb.npy").astype(np.float64); base = logit(p)
    nE = len(y) // 10; Y = y.reshape(-1, 10); has = Y.max(1) == 1; Yh = Y[has]
    print("feature alone: global AUC, within-event AUC")
    for k_, v in F.items():
        if not (k_.endswith("_rk") or k_.endswith("_dmax")):
            print(f"  {k_:14s} {roc_auc_score(y, v):.4f}  {within_ev(v.reshape(-1, 10)[has], Yh).mean():.4f}")
    groups = {"cons": [k for k in F if k.startswith("cons")], "als": [k for k in F if k.startswith("als")],
              "spec": [k for k in F if k.startswith("spec")]}
    groups["all"] = sum(groups.values(), [])
    fold = rng.random(nE) < 0.5; rf = np.repeat(fold, 10)
    B = [rng.integers(0, nE, nE) for _ in range(300)]
    Bw = [np.repeat(np.bincount(b, minlength=nE).astype(np.float64), 10) for b in B]
    pos = -np.ones(nE, np.int64); pos[has] = np.arange(has.sum()); Bh = [pos[b][pos[b] >= 0] for b in B]
    prm = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=400, feature_fraction=0.7,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, num_threads=12, verbose=-1, seed=0)

    def run(cs):
        M = X if not cs else np.hstack([X, np.stack([F[k] for k in cs], 1)])
        o = np.zeros(len(y))
        for f in (True, False):
            tr_, te_ = rf == f, rf != f
            b = lgb.train(prm, lgb.Dataset(M[tr_], y[tr_], init_score=base[tr_]), 200)
            o[te_] = b.predict(M[te_], raw_score=True) + base[te_]
        return o

    sc = lambda s: (np.argsort(s, kind="stable"), roc_auc_score(y, s), within_ev(s.reshape(-1, 10)[has], Yh))
    oc, gc, wc = sc(run([])); gcb = np.array([wauc(oc, y, w) for w in Bw])
    print(f"control (141 features, residual on p_lgb): global {gc:.5f} (p_lgb {roc_auc_score(y, base):.5f})")
    for g, cs in groups.items():
        o_, gg, ww = sc(run(cs)); d = np.array([wauc(o_, y, w) for w in Bw]) - gcb; dw = ww - wc
        v = [dw[b].mean() for b in Bh]
        print(f"  + {g:5s} vs control: global {gg - gc:+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}], "
              f"within {dw.mean():+.5f} [{np.percentile(v, 2.5):+.5f}, {np.percentile(v, 97.5):+.5f}]", flush=True)


if __name__ == "__main__":
    {"build": build, "test": test}[sys.argv[1]]()
