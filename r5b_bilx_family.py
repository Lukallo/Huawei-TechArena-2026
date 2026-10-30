#!/usr/bin/env python3
"""Q11 follow-up: the tsfx24e GBDT family (r5b_q11_family.py: tsf K24 cache + 38 exposure features) plus a LEARNED
bilinear exposure score bx = e_u^T A f_i (A: 24x24), the production form of r5b_bilin.py (residual test: +0.0005 on
top of the exposure blocks).

A is fitted as an 11-way conditional logit z_k = s * logit(postU_pclick)_k + e_u^T A f_k (+ no-click constant) on
TRAINING rows only:
  * training block d (cutoff day d): A cross-fitted over a 2-fold user split inside the block (a row's bx never uses
    its own label), in that block's exposure basis;
  * test rows (VAL_DAY=4 or eval): the mean over blocks of R_d A_d R_d^T, where R_d is the orthogonal Procrustes map
    from the test cutoff's item factors to block d's (the SVD basis is arbitrary per cutoff). No test label is read.
e_u and f_i are exactly the leak-safe ones of r5b_expo.py (impressions strictly before the cutoff + own slate).

  MODE=val   python r5b_bilx_family.py   # -> data/pt2tsx24b_pva_bag.npy (+ Rva/yva), compare with tsfx24e 0.81455
  MODE=final python r5b_bilx_family.py   # -> data/l1/tsfx24b_ev.npy
"""
import os
import time

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import svds
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from r5b_expo import exposure_feats, first_event_mask, NU, NI

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
MODE = os.environ.get("MODE", "val"); NT = int(os.environ.get("N_THREADS", 8))
DAY, T0 = 86400, 1737331200; F32 = np.float32; K = 24
torch.set_num_threads(NT); torch.manual_seed(0)
BAG_CFGS = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=1500),
            dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, n=1200)]
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
r_ts = T["e_ts"][T["r_ev"]]
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
if MODE == "val":
    D, PRE = "data/spec", "pt2tsn24_"
    Xtr = np.load(f"{D}/{PRE}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{D}/{PRE}ytr.npy"); Rtr = np.load(f"{D}/{PRE}Rtr.npy")
    Xte = np.load(f"{D}/{PRE}Xva.npy"); Rte = np.load(f"{D}/{PRE}Rva.npy"); yte = np.load(f"{D}/{PRE}yva.npy")
    cols = open(f"{D}/{PRE}cols.txt").read().split(); scale = 1.0; c_te = T0 + 4 * DAY
    te_u, te_i, te_ts = T["r_user"][Rte], T["r_item"][Rte], r_ts[Rte]
else:
    Xtr = np.load("data/final_Xtr.npy", mmap_mode="r"); ytr = np.load("data/final_ytr.npy"); Rtr = np.load("data/final_Rtr.npy")
    Xte = np.load("data/final_Xev.npy"); Rte = np.load("data/final_Rev.npy"); yte = None
    cols = open("data/final_cols.txt").read().split(); scale = 1.1; c_te = T0 + 7 * DAY
    te_u, te_i, te_ts = E["r_user"][Rte], E["r_item"][Rte], E["e_ts"][E["r_ev"][Rte]]
cb = cols.index("postU_pclick")
ets = r_ts[Rtr]
blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(starts):
    blk[s:] = b + 1
assert ((ets >= T0 + blk * DAY)).all(), "a training row lies before its block's cutoff"
say(f"{MODE}: train rows {len(Rtr):,}, blocks {[(int(d), int((blk == d).sum())) for d in np.unique(blk)]}")


def core(c, tgt_u, tgt_i, first_mask, pw=0.5):
    """Item factors Fi and per-row (e_u, f_i), identical to r5b_expo.exposure_feats (same SVD, random_state=0)."""
    m = r_ts < c                                                    # leak check: base impressions strictly before c
    base_u = T["r_user"][m].astype(np.int64); base_i = T["r_item"][m].astype(np.int64)
    tgt_u = tgt_u.astype(np.int64); tgt_i = tgt_i.astype(np.int64)
    su = np.r_[base_u, tgt_u[first_mask]]; si = np.r_[base_i, tgt_i[first_mask]]
    key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(cc, 1) ** pw)
    _, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0)
    o = np.argsort(-s); Fi = Vt[o].T * np.sqrt(s[o]); Fi = (Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)).astype(F32)
    nb = np.bincount(base_u, minlength=NU).astype(F32)
    Pb = np.zeros((NU, K), F32); np.add.at(Pb, base_u, Fi[base_i])
    fi = Fi[tgt_i]; own = fi.reshape(-1, 10, K).sum(1)
    e_ev = (Pb[tgt_u.reshape(-1, 10)[:, 0]] + own) / (nb[tgt_u.reshape(-1, 10)[:, 0]] + 10)[:, None]
    return Fi, e_ev.astype(F32), fi.reshape(-1, 10, K)


def fit_A(e, f, off, y):
    """11-way conditional logit, returns A (K x K). e (n_ev,K), f (n_ev,10,K), off (n_ev,10), y (n_ev,10)."""
    e, f, off = (torch.as_tensor(np.asarray(a, np.float64)) for a in (e, f, off))
    tgt = torch.as_tensor(np.where(y.max(1) > 0, y.argmax(1), 10))
    p = {"s": torch.tensor(1.0, dtype=torch.float64, requires_grad=True),
         "c0": torch.tensor([2.0], dtype=torch.float64, requires_grad=True),
         "A": torch.zeros(K, K, dtype=torch.float64, requires_grad=True)}
    opt = torch.optim.LBFGS(list(p.values()), lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = p["s"] * off + torch.einsum("bd,de,bke->bk", e, p["A"], f)
        l = torch.nn.functional.cross_entropy(torch.cat([z, p["c0"].expand(len(z), 1)], 1), tgt) + 1e-4 * (p["A"] ** 2).sum()
        l.backward(); return l
    for _ in range(3):
        opt.step(closure)
    return p["A"].detach().numpy().astype(F32), float(p["s"])


def bil_feats(e, f, A):
    v = np.einsum("bd,de,bke->bk", e, A, f).astype(F32)            # (n_ev, 10)
    return {"bx": v.ravel(), "bx_dmax": (v - v.max(1, keepdims=True)).ravel(),
            "bx_rk": v.argsort(1).argsort(1).ravel().astype(F32)}


BX = ["bx", "bx_dmax", "bx_rk"]
# test cutoff first (its basis is the target of every rotation)
fm_te = first_event_mask(te_u, te_ts)
Fte = exposure_feats(T["r_user"][r_ts < c_te], T["r_item"][r_ts < c_te], te_u, te_i, fm_te); names = sorted(Fte)
Ate = np.column_stack([Fte[k] for k in names]).astype(F32); del Fte
Fi_te, e_te, f_te = core(c_te, te_u, te_i, fm_te)
Ftr = np.zeros((len(Rtr), len(names) + len(BX)), F32)
A_rot = []
for d in np.unique(blk):
    m = np.flatnonzero(blk == d); rr = Rtr[m]; c = T0 + d * DAY
    u, i, ts = T["r_user"][rr], T["r_item"][rr], r_ts[rr]
    fm = first_event_mask(u, ts)
    Fd = exposure_feats(T["r_user"][r_ts < c], T["r_item"][r_ts < c], u, i, fm)
    Ftr[m, :len(names)] = np.column_stack([Fd[k] for k in names]); del Fd
    Fi_d, e_d, f_d = core(c, u, i, fm)
    off = logit(np.asarray(Xtr[m, cb], dtype=np.float64)).reshape(-1, 10); yy = ytr[m].reshape(-1, 10)
    fold = (u.reshape(-1, 10)[:, 0] % 2).astype(bool)
    bx = np.zeros(yy.shape, F32); As = []
    for fo in (False, True):
        A, s_ = fit_A(e_d[fold != fo], f_d[fold != fo], off[fold != fo], yy[fold != fo]); As.append(A)
        sel = fold == fo
        bx[sel] = np.einsum("bd,de,bke->bk", e_d[sel], A, f_d[sel])
        say(f"  block {d} fold {int(fo)}: s {s_:.3f}, |A| {np.linalg.norm(A):.2f}, diag[:8] {np.round(np.diag(A)[:8], 2).tolist()}")
    Ftr[m, len(names):] = np.column_stack([bx.ravel(), (bx - bx.max(1, keepdims=True)).ravel(),
                                          bx.argsort(1).argsort(1).ravel().astype(F32)])
    Ad = (As[0] + As[1]) / 2
    U_, _, Wt = np.linalg.svd(Fi_te.T.astype(np.float64) @ Fi_d.astype(np.float64)); R = (U_ @ Wt).astype(F32)
    res = np.linalg.norm(Fi_te @ R - Fi_d) / np.linalg.norm(Fi_d)
    A_rot.append(R @ Ad @ R.T)
    # within-block check of the cross-fitted score (labels of the block, honest by the fold split)
    hv = yy.max(1) > 0; sc = bx[hv][yy[hv] == 1][:, None]
    win = (((bx[hv] < sc).sum(1) + 0.5 * ((bx[hv] == sc).sum(1) - 1)) / 9).mean()
    say(f"  block {d}: cross-fitted bx within-event AUC {win:.4f}; Procrustes residual to test basis {res:.3f}")
    del Fi_d, e_d, f_d, off
A_te = np.mean(A_rot, 0)
Bte = bil_feats(e_te, f_te, A_te)
Ate = np.hstack([Ate, np.column_stack([Bte[k] for k in BX])]); names = names + BX
if yte is not None:
    yy = yte.reshape(-1, 10); bx = Bte["bx"].reshape(-1, 10); hv = yy.max(1) > 0; sc = bx[hv][yy[hv] == 1][:, None]
    say(f"  TEST bx within-event AUC {(((bx[hv] < sc).sum(1) + 0.5 * ((bx[hv] == sc).sum(1) - 1)) / 9).mean():.4f}, "
        f"global (standalone) {roc_auc_score(yte, Bte['bx']):.5f}")
del Fi_te, e_te, f_te
init_tr = np.empty(len(Rtr))
for s in range(0, len(Rtr), 500000):
    init_tr[s:s + 500000] = logit(np.asarray(Xtr[s:s + 500000, cb], dtype=np.float64))


class Seq(lgb.Sequence):
    def __init__(self, X, F):
        self.X, self.F, self.batch_size = X, F, 200000

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return np.r_[self.X[idx], self.F[idx]].astype(np.float64)
        return np.hstack([np.asarray(self.X[idx], dtype=F32), self.F[idx]])


dtr = lgb.Dataset(Seq(Xtr, Ftr), ytr, init_score=init_tr, free_raw_data=True, params={"num_threads": NT, "verbose": -1})
dtr.construct(); del Ftr
XT = np.hstack([Xte, Ate]); del Xte, Ate
init_te = logit(XT[:, cb].astype(np.float64))
rk = np.zeros(len(XT))
for cf in BAG_CFGS:
    cf = dict(cf); n = int(cf.pop("n") * scale)
    for seed in (1, 2):
        prm = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                   num_threads=NT, seed=seed, **cf)
        mdl = lgb.train(prm, dtr, n)
        z = mdl.predict(XT, raw_score=True) + init_te
        rk += rankdata(z)
        msg = f"  bilx model {cf} seed {seed}: {n} rounds"
        if yte is not None:
            msg += f", single AUC {roc_auc_score(yte, z):.5f}, bag so far {roc_auc_score(yte, rk):.5f}"
        say(msg)
        if seed == 1 and cf["num_leaves"] == 31:
            imp = mdl.feature_importance("gain"); allc = cols + names; order = np.argsort(-imp)
            say("  bx gain ranks:", {c: int(np.where(order == allc.index(c))[0][0]) for c in BX})
p = rk / rk.max()
if MODE == "val":
    np.save("data/pt2tsx24b_pva_bag.npy", p)
    for nm, src in (("Rva", Rte), ("yva", yte)):
        np.save(f"data/pt2tsx24b_{nm}.npy", src)
    pe = np.load("data/pt2tsx24e_pva_bag.npy"); assert (np.load("data/pt2tsx24e_Rva.npy") == Rte).all()
    nE = len(yte) // 10; rng = np.random.default_rng(0)
    rows = [(rng.integers(0, nE, nE)[:, None] * 10 + np.arange(10)).ravel() for _ in range(200)]
    dd = [roc_auc_score(yte[r], p[r]) - roc_auc_score(yte[r], pe[r]) for r in rows]
    say(f"VAL bilx bag {roc_auc_score(yte, p):.5f} vs tsfx24e {roc_auc_score(yte, pe):.5f}: "
        f"{np.mean(dd):+.5f} [{np.percentile(dd, 2.5):+.5f}, {np.percentile(dd, 97.5):+.5f}]")
else:
    os.makedirs("data/l1", exist_ok=True); np.save("data/l1/tsfx24b_ev.npy", p)
    say(f"wrote data/l1/tsfx24b_ev.npy ({len(p):,} rows, aligned with data/final_Rev.npy)")
